#include "BoTSORT.h"

#include <optional>
#include <unordered_set>

#include <opencv2/imgproc.hpp>

#include "DataType.h"
// Motion-only build: INIReader.h removed. It was included but unused here; the
// .ini config loaders live in the *Params.cpp stubs (never executed).
#include "matching.h"
#include "profiler.h"

namespace
{
template<typename T>
bool requires_load(const Config<T> &config)
{
    return std::holds_alternative<std::string>(config) &&
           !std::get<std::string>(config).empty();
}

template<typename T>
bool not_empty(const Config<T> &config)
{
    bool has_config = !std::holds_alternative<std::monostate>(config);
    bool is_non_empty = !(std::holds_alternative<std::string>(config) &&
                          std::get<std::string>(config).empty());

    return has_config && is_non_empty;
}

template<typename T>
T fetch_config(const Config<T> &config,
               std::function<T(const std::string &)> loader)
{
    if (std::holds_alternative<T>(config))
    {
        return std::get<T>(config);
    }

    if (requires_load(config))
    {
        return loader(std::get<std::string>(config));
    }

    throw std::runtime_error("Config is empty");
}
}// namespace

BoTSORT::BoTSORT(const Config<TrackerParams> &tracker_config,
                 const Config<GMC_Params> &gmc_config,
                 const Config<ReIDParams> &reid_config,
                 const std::string &reid_onnx_model_path)
{
    auto tracker_params = fetch_config<TrackerParams>(
            tracker_config, TrackerParams::load_config);
    _load_params_from_config(tracker_params);

    // Tracker module
    _frame_id = 0;
    _buffer_size = static_cast<uint8_t>(_frame_rate / 30.0 * _track_buffer);
    _max_time_lost = _buffer_size;
    _kalman_filter = std::make_unique<KalmanFilter>(
            static_cast<double>(1.0 / _frame_rate));


    // Re-ID module, load visual feature extractor here
    if (_reid_enabled && not_empty(reid_config) &&
        reid_onnx_model_path.size() > 0)
    {
        auto reid_params =
                fetch_config<ReIDParams>(reid_config, ReIDParams::load_config);
        _reid_model =
                std::make_unique<ReIDModel>(reid_params, reid_onnx_model_path);
    }
    else
    {
        std::cout << "Re-ID module disabled" << std::endl;
        _reid_enabled = false;
    }

    // Global motion compensation module
    if (_gmc_enabled && not_empty(gmc_config))
    {
        auto gmc_params = fetch_config<
                GMC_Params>(gmc_config, [this](const std::string &config_path) {
            return GMC_Params::load_config(
                    GlobalMotionCompensation::GMC_method_map[_gmc_method_name],
                    config_path);
        });
        _gmc_algo = std::make_unique<GlobalMotionCompensation>(gmc_params);
    }
    else
    {
        std::cout << "GMC disabled" << std::endl;
        _gmc_enabled = false;
    }
}


std::vector<std::shared_ptr<Track>>
BoTSORT::track(const std::vector<Detection> &detections, const cv::Mat &frame)
{
    return track_observed(
            detections, frame,
            {cv::Rect(0, 0, frame.cols, frame.rows)});
}


std::vector<std::shared_ptr<Track>>
BoTSORT::predict_only(const cv::Mat &frame)
{
    return _predict_only(&frame);
}

std::vector<std::shared_ptr<Track>>
BoTSORT::predict_only()
{
    CV_Assert(!_gmc_enabled && !_reid_enabled);
    return _predict_only(nullptr);
}

std::vector<std::shared_ptr<Track>>
BoTSORT::_predict_only(const cv::Mat *frame)
{
    PROFILE_FUNCTION();
    _frame_id++;

    std::vector<std::shared_ptr<Track>> unconfirmed_tracks;
    std::vector<std::shared_ptr<Track>> tracks_pool;
    _predict_tracks(frame, {}, &tracks_pool, &unconfirmed_tracks);

    // A SKIP must not change active/unconfirmed state. Updating the frame of
    // active tracks makes a later observed miss start a fresh lost interval;
    // retained lost tracks intentionally keep their last observed frame so
    // their retention window ages globally.
    for (const std::shared_ptr<Track> &track: _tracked_tracks)
    {
        if (track->state == TrackState::Tracked)
            track->frame_id = _frame_id;
    }

    std::vector<std::shared_ptr<Track>> removed_tracks;
    _expire_lost_tracks(&removed_tracks);
    _lost_tracks = _remove_from_list(_lost_tracks, removed_tracks);
    return _output_tracks();
}


std::vector<std::shared_ptr<Track>>
BoTSORT::track_observed(const std::vector<Detection> &detections,
                        const cv::Mat &frame,
                        const std::vector<cv::Rect> &observed_rois)
{
    return _track_observed(detections, frame.size(), observed_rois, &frame);
}

std::vector<std::shared_ptr<Track>>
BoTSORT::track_observed(const std::vector<Detection> &detections,
                        const cv::Size &frame_size,
                        const std::vector<cv::Rect> &observed_rois)
{
    CV_Assert(!_gmc_enabled && !_reid_enabled);
    return _track_observed(detections, frame_size, observed_rois, nullptr);
}

std::vector<std::shared_ptr<Track>>
BoTSORT::_track_observed(const std::vector<Detection> &detections,
                         const cv::Size &frame_size,
                         const std::vector<cv::Rect> &observed_rois,
                         const cv::Mat *frame)
{
    PROFILE_FUNCTION();
    ////////////////// CREATE TRACK OBJECT FOR ALL THE DETECTIONS //////////////////
    // For all detections, extract features, create tracks and classify on the segregate of confidence
    _frame_id++;
    std::vector<std::shared_ptr<Track>> activated_tracks, refind_tracks;
    std::vector<std::shared_ptr<Track>> detections_high_conf,
            detections_low_conf;
    detections_low_conf.reserve(detections.size()),
            detections_high_conf.reserve(detections.size());

    std::vector<Detection> sanitized_detections = detections;
    if (!detections.empty())
    {
        for (Detection &detection: sanitized_detections)
        {
            detection.bbox_tlwh.x = std::max(0.0f, detection.bbox_tlwh.x);
            detection.bbox_tlwh.y = std::max(0.0f, detection.bbox_tlwh.y);
            detection.bbox_tlwh.width =
                    std::min(static_cast<float>(frame_size.width - 1),
                             detection.bbox_tlwh.width);
            detection.bbox_tlwh.height =
                    std::min(static_cast<float>(frame_size.height - 1),
                             detection.bbox_tlwh.height);

            std::shared_ptr<Track> tracklet;
            std::vector<float> tlwh = {
                    detection.bbox_tlwh.x, detection.bbox_tlwh.y,
                    detection.bbox_tlwh.width, detection.bbox_tlwh.height};

            if (detection.confidence > _track_low_thresh)
            {
                if (_reid_enabled)
                {
                    FeatureVector embedding =
                            _extract_features(*frame, detection.bbox_tlwh);
                    tracklet = std::make_shared<Track>(
                            tlwh, detection.confidence, detection.class_id,
                            embedding);
                }
                else
                    tracklet = std::make_shared<Track>(
                            tlwh, detection.confidence, detection.class_id);

                if (detection.confidence >= _track_high_thresh)
                    detections_high_conf.push_back(tracklet);
                else
                    detections_low_conf.push_back(tracklet);
            }
        }
    }

    // The shared prediction helper owns the tracked/unconfirmed partition so
    // callers cannot accidentally predict an unconfirmed track twice.
    std::vector<std::shared_ptr<Track>> unconfirmed_tracks;
    ////////////////// Apply KF predict and GMC before running association algorithm //////////////////
    std::vector<std::shared_ptr<Track>> tracks_pool;
    _predict_tracks(frame, sanitized_detections, &tracks_pool,
                    &unconfirmed_tracks);
    ////////////////// Apply KF predict and GMC before running association algorithm //////////////////


    ////////////////// ASSOCIATION ALGORITHM STARTS HERE //////////////////
    ////////////////// First association, with high score detection boxes //////////////////
    // Find IoU distance between all tracked tracks and high confidence detections
    CostMatrix iou_dists, raw_emd_dist, iou_dists_mask_1st_association,
            emd_dist_mask_1st_association;

    std::tie(iou_dists, iou_dists_mask_1st_association) =
            iou_distance(tracks_pool, detections_high_conf, _proximity_thresh);
    fuse_score(iou_dists,
               detections_high_conf);// Fuse the score with IoU distance

    if (_reid_enabled)
    {
        // If re-ID is enabled, find the embedding distance between all tracked tracks and high confidence detections
        std::tie(raw_emd_dist, emd_dist_mask_1st_association) =
                embedding_distance(tracks_pool, detections_high_conf,
                                   _appearance_thresh,
                                   _reid_model->get_distance_metric());
        fuse_motion(*_kalman_filter, raw_emd_dist, tracks_pool,
                    detections_high_conf,
                    _lambda);// Fuse the motion with embedding distance
    }

    // Fuse the IoU distance and embedding distance to get the final distance matrix
    CostMatrix distances_first_association = fuse_iou_with_emb(
            iou_dists, raw_emd_dist, iou_dists_mask_1st_association,
            emd_dist_mask_1st_association);

    // Perform linear assignment on the final distance matrix, LAPJV algorithm is used here
    AssociationData first_associations =
            linear_assignment(distances_first_association, _match_thresh);

    // Update the tracks with the associated detections
    for (const std::pair<int, int> &match: first_associations.matches)
    {
        const std::shared_ptr<Track> &track = tracks_pool[match.first];
        const std::shared_ptr<Track> &detection =
                detections_high_conf[match.second];

        // If track was being actively tracked, we update the track with the new associated detection
        if (track->state == TrackState::Tracked)
        {
            track->update(*_kalman_filter, *detection, _frame_id);
            activated_tracks.push_back(track);
        }
        else
        {
            // If track was not being actively tracked, we re-activate the track with the new associated detection
            // NOTE: There should be a minimum number of frames before a track is re-activated
            track->re_activate(*_kalman_filter, *detection, _frame_id, false);
            refind_tracks.push_back(track);
        }
    }
    ////////////////// First association, with high score detection boxes //////////////////


    ////////////////// Second association, with low score detection boxes //////////////////
    // Get all unmatched but tracked tracks after the first association, these tracks will be used for the second association
    std::vector<std::shared_ptr<Track>> unmatched_tracks_after_1st_association;
    for (int track_idx: first_associations.unmatched_track_indices)
    {
        const std::shared_ptr<Track> &track = tracks_pool[track_idx];
        if (track->state == TrackState::Tracked)
        {
            unmatched_tracks_after_1st_association.push_back(track);
        }
    }

    // Find IoU distance between unmatched but tracked tracks left after the first association and low confidence detections
    CostMatrix iou_dists_second;
    iou_dists_second = iou_distance(unmatched_tracks_after_1st_association,
                                    detections_low_conf);

    // Perform linear assignment on the distance matrix, LAPJV algorithm is used here
    AssociationData second_associations =
            linear_assignment(iou_dists_second, 0.5);

    // Update the tracks with the associated detections
    for (const std::pair<int, int> &match: second_associations.matches)
    {
        const std::shared_ptr<Track> &track =
                unmatched_tracks_after_1st_association[match.first];
        const std::shared_ptr<Track> &detection =
                detections_low_conf[match.second];

        // If track was being actively tracked, we update the track with the new associated detection
        if (track->state == TrackState::Tracked)
        {
            track->update(*_kalman_filter, *detection, _frame_id);
            activated_tracks.push_back(track);
        }
        else
        {
            // If track was not being actively tracked, we re-activate the track with the new associated detection
            // NOTE: There should be a minimum number of frames before a track is re-activated
            track->re_activate(*_kalman_filter, *detection, _frame_id, false);
            refind_tracks.push_back(track);
        }
    }

    // The tracks that are not associated with any detection even after the second association are marked as lost
    std::vector<std::shared_ptr<Track>> lost_tracks;
    for (int unmatched_track_index: second_associations.unmatched_track_indices)
    {
        const std::shared_ptr<Track> &track =
                unmatched_tracks_after_1st_association[unmatched_track_index];
        if (track->state != TrackState::Lost &&
            _center_is_observed(track, observed_rois, frame_size))
        {
            track->mark_lost();
            lost_tracks.push_back(track);
        }
        else if (track->state == TrackState::Tracked)
        {
            // This refresh supplied no negative evidence for a track outside
            // every observed ROI. Keep its active clock aligned with the
            // global frame clock so a later observed miss starts a new lost
            // retention interval instead of inheriting stale time.
            track->frame_id = _frame_id;
        }
    }
    ////////////////// Second association, with low score detection boxes //////////////////


    ////////////////// Deal with unconfirmed tracks //////////////////
    std::vector<std::shared_ptr<Track>>
            unmatched_detections_after_1st_association;
    for (int detection_idx: first_associations.unmatched_det_indices)
    {
        const std::shared_ptr<Track> &detection =
                detections_high_conf[detection_idx];
        unmatched_detections_after_1st_association.push_back(detection);
    }

    //Find IoU distance between unconfirmed tracks and high confidence detections left after the first association
    CostMatrix iou_dists_unconfirmed, raw_emd_dist_unconfirmed,
            iou_dists_mask_unconfirmed, emd_dist_mask_unconfirmed;

    std::tie(iou_dists_unconfirmed, iou_dists_mask_unconfirmed) = iou_distance(
            unconfirmed_tracks, unmatched_detections_after_1st_association,
            _proximity_thresh);
    fuse_score(iou_dists_unconfirmed,
               unmatched_detections_after_1st_association);

    if (_reid_enabled)
    {
        // Find embedding distance between unconfirmed tracks and high confidence detections left after the first association
        std::tie(raw_emd_dist_unconfirmed, emd_dist_mask_unconfirmed) =
                embedding_distance(unconfirmed_tracks,
                                   unmatched_detections_after_1st_association,
                                   _appearance_thresh,
                                   _reid_model->get_distance_metric());
        fuse_motion(*_kalman_filter, raw_emd_dist_unconfirmed,
                    unconfirmed_tracks,
                    unmatched_detections_after_1st_association, _lambda);
    }

    // Fuse the IoU distance and the embedding distance
    CostMatrix distances_unconfirmed = fuse_iou_with_emb(
            iou_dists_unconfirmed, raw_emd_dist_unconfirmed,
            iou_dists_mask_unconfirmed, emd_dist_mask_unconfirmed);

    // Perform linear assignment on the distance matrix, LAPJV algorithm is used here
    AssociationData unconfirmed_associations =
            linear_assignment(distances_unconfirmed, 0.7);

    for (const std::pair<int, int> &match: unconfirmed_associations.matches)
    {
        const std::shared_ptr<Track> &track = unconfirmed_tracks[match.first];
        const std::shared_ptr<Track> &detection =
                unmatched_detections_after_1st_association[match.second];

        // If the unconfirmed track is associated with a detection we update the track with the new associated detection
        // and add the track to the activated tracks list
        track->update(*_kalman_filter, *detection, _frame_id);
        activated_tracks.push_back(track);
    }

    // All the unconfirmed tracks that are not associated with any detection are marked as removed
    std::vector<std::shared_ptr<Track>> removed_tracks;
    for (int unmatched_track_index:
         unconfirmed_associations.unmatched_track_indices)
    {
        const std::shared_ptr<Track> &track =
                unconfirmed_tracks[unmatched_track_index];
        if (_center_is_observed(track, observed_rois, frame_size))
        {
            track->mark_removed();
            removed_tracks.push_back(track);
        }
    }
    ////////////////// Deal with unconfirmed tracks //////////////////


    ////////////////// Initialize new tracks //////////////////
    std::vector<std::shared_ptr<Track>> unmatched_high_conf_detections;
    for (int detection_idx: unconfirmed_associations.unmatched_det_indices)
    {
        const std::shared_ptr<Track> &detection =
                unmatched_detections_after_1st_association[detection_idx];
        unmatched_high_conf_detections.push_back(detection);
    }

    // Initialize new tracks for the high confidence detections left after all the associations
    for (const std::shared_ptr<Track> &detection:
         unmatched_high_conf_detections)
    {
        if (detection->get_score() >= _new_track_thresh)
        {
            detection->activate(*_kalman_filter, _frame_id);
            activated_tracks.push_back(detection);
        }
    }
    ////////////////// Initialize new tracks //////////////////


    ////////////////// Update lost tracks state //////////////////
    for (const std::shared_ptr<Track> &track: _lost_tracks)
    {
        if (_frame_id - track->end_frame() > _max_time_lost)
        {
            track->mark_removed();
            removed_tracks.push_back(track);
        }
    }
    ////////////////// Update lost tracks state //////////////////


    ////////////////// Clean up the track lists //////////////////
    std::vector<std::shared_ptr<Track>> updated_tracked_tracks;
    for (const std::shared_ptr<Track> &_tracked_track: _tracked_tracks)
    {
        if (_tracked_track->state == TrackState::Tracked)
        {
            updated_tracked_tracks.push_back(_tracked_track);
        }
    }
    _tracked_tracks =
            _merge_track_lists(updated_tracked_tracks, activated_tracks);
    _tracked_tracks = _merge_track_lists(_tracked_tracks, refind_tracks);

    _lost_tracks = _merge_track_lists(_lost_tracks, lost_tracks);
    _lost_tracks = _remove_from_list(_lost_tracks, _tracked_tracks);
    _lost_tracks = _remove_from_list(_lost_tracks, removed_tracks);

    std::vector<std::shared_ptr<Track>> tracked_tracks_cleaned,
            lost_tracks_cleaned;
    _remove_duplicate_tracks(tracked_tracks_cleaned, lost_tracks_cleaned,
                             _tracked_tracks, _lost_tracks);
    _tracked_tracks = tracked_tracks_cleaned,
    _lost_tracks = lost_tracks_cleaned;
    ////////////////// Clean up the track lists //////////////////


    ////////////////// Update output tracks //////////////////
    std::vector<std::shared_ptr<Track>> output_tracks;
    for (const std::shared_ptr<Track> &track: _tracked_tracks)
    {
        if (track->is_activated)
        {
            output_tracks.push_back(track);
        }
    }
    ////////////////// Update output tracks //////////////////

    return output_tracks;
}


bool BoTSORT::_center_is_observed(
        const std::shared_ptr<Track> &track,
        const std::vector<cv::Rect> &observed_rois,
        const cv::Size &frame_size)
{
    const std::vector<float> tlwh = track->get_tlwh();
    if (tlwh.size() < 4)
        return false;
    float center_x = tlwh[0] + tlwh[2] / 2.0F;
    float center_y = tlwh[1] + tlwh[3] / 2.0F;
    if (center_x < 0.0F || center_y < 0.0F ||
        center_x >= frame_size.width || center_y >= frame_size.height)
    {
        const cv::Rect_<float> visible =
                cv::Rect_<float>(tlwh[0], tlwh[1], tlwh[2], tlwh[3]) &
                cv::Rect_<float>(0.0F, 0.0F, frame_size.width,
                                 frame_size.height);
        // An observed refresh must not retain an off-screen track forever as
        // "unobserved". For a partly visible box, use its visible center so a
        // partial refresh elsewhere still supplies no negative evidence.
        if (visible.empty())
            return !observed_rois.empty();
        center_x = visible.x + visible.width / 2.0F;
        center_y = visible.y + visible.height / 2.0F;
    }
    for (const cv::Rect &roi: observed_rois)
    {
        if (center_x >= roi.x && center_y >= roi.y &&
            center_x < roi.x + roi.width && center_y < roi.y + roi.height)
            return true;
    }
    return false;
}


void BoTSORT::_predict_tracks(
        const cv::Mat *frame, const std::vector<Detection> &detections,
        std::vector<std::shared_ptr<Track>> *tracks_pool,
        std::vector<std::shared_ptr<Track>> *unconfirmed_tracks)
{
    std::vector<std::shared_ptr<Track>> tracked_tracks;
    for (const std::shared_ptr<Track> &track: _tracked_tracks)
    {
        if (!track->is_activated)
            unconfirmed_tracks->push_back(track);
        else
            tracked_tracks.push_back(track);
    }

    *tracks_pool = _merge_track_lists(tracked_tracks, _lost_tracks);
    Track::multi_predict(*tracks_pool, *_kalman_filter);
    if (_gmc_enabled)
    {
        const std::vector<cv::Rect_<float>> foreground_boxes =
                _foreground_boxes(detections, *tracks_pool,
                                  *unconfirmed_tracks);
        HomographyMatrix H =
                _gmc_algo->apply(*frame, detections, foreground_boxes);
        Track::multi_gmc(*tracks_pool, H);
        Track::multi_gmc(*unconfirmed_tracks, H);
    }
}


std::vector<cv::Rect_<float>> BoTSORT::_foreground_boxes(
        const std::vector<Detection> &detections,
        const std::vector<std::shared_ptr<Track>> &tracks_pool,
        const std::vector<std::shared_ptr<Track>> &unconfirmed_tracks) const
{
    std::vector<cv::Rect_<float>> boxes;
    boxes.reserve(detections.size() + tracks_pool.size() +
                  unconfirmed_tracks.size());
    for (const Detection &detection: detections)
        boxes.push_back(detection.bbox_tlwh);
    for (const std::shared_ptr<Track> &track: tracks_pool)
    {
        const std::vector<float> tlwh = track->get_tlwh();
        if (tlwh.size() >= 4)
            boxes.emplace_back(tlwh[0], tlwh[1], tlwh[2], tlwh[3]);
    }
    for (const std::shared_ptr<Track> &track: unconfirmed_tracks)
    {
        const std::vector<float> tlwh = track->get_tlwh();
        if (tlwh.size() >= 4)
            boxes.emplace_back(tlwh[0], tlwh[1], tlwh[2], tlwh[3]);
    }
    return boxes;
}


void BoTSORT::_expire_lost_tracks(
        std::vector<std::shared_ptr<Track>> *removed_tracks)
{
    for (const std::shared_ptr<Track> &track: _lost_tracks)
    {
        if (_frame_id - track->end_frame() > _max_time_lost)
        {
            track->mark_removed();
            removed_tracks->push_back(track);
        }
    }
}


std::vector<std::shared_ptr<Track>> BoTSORT::_output_tracks() const
{
    std::vector<std::shared_ptr<Track>> output_tracks;
    for (const std::shared_ptr<Track> &track: _tracked_tracks)
    {
        if (track->is_activated && track->state == TrackState::Tracked)
            output_tracks.push_back(track);
    }
    return output_tracks;
}


FeatureVector BoTSORT::_extract_features(const cv::Mat &frame,
                                         const cv::Rect_<float> &bbox_tlwh)
{
    cv::Mat patch = frame(bbox_tlwh);
    return _reid_model->extract_features(patch);
}


std::vector<std::shared_ptr<Track>>
BoTSORT::_merge_track_lists(std::vector<std::shared_ptr<Track>> &tracks_list_a,
                            std::vector<std::shared_ptr<Track>> &tracks_list_b)
{
    std::map<int, bool> exists;
    std::vector<std::shared_ptr<Track>> merged_tracks_list;

    for (const std::shared_ptr<Track> &track: tracks_list_a)
    {
        exists[track->track_id] = true;
        merged_tracks_list.push_back(track);
    }

    for (const std::shared_ptr<Track> &track: tracks_list_b)
    {
        if (exists.find(track->track_id) == exists.end())
        {
            exists[track->track_id] = true;
            merged_tracks_list.push_back(track);
        }
    }

    return merged_tracks_list;
}


std::vector<std::shared_ptr<Track>> BoTSORT::_remove_from_list(
        std::vector<std::shared_ptr<Track>> &tracks_list,
        std::vector<std::shared_ptr<Track>> &tracks_to_remove)
{
    std::map<int, bool> exists;
    std::vector<std::shared_ptr<Track>> new_tracks_list;

    for (const std::shared_ptr<Track> &track: tracks_to_remove)
    {
        exists[track->track_id] = true;
    }

    for (const std::shared_ptr<Track> &track: tracks_list)
    {
        if (exists.find(track->track_id) == exists.end())
        {
            new_tracks_list.push_back(track);
        }
    }

    return new_tracks_list;
}


void BoTSORT::_remove_duplicate_tracks(
        std::vector<std::shared_ptr<Track>> &result_tracks_a,
        std::vector<std::shared_ptr<Track>> &result_tracks_b,
        std::vector<std::shared_ptr<Track>> &tracks_list_a,
        std::vector<std::shared_ptr<Track>> &tracks_list_b)
{
    CostMatrix iou_dists = iou_distance(tracks_list_a, tracks_list_b);

    std::unordered_set<size_t> dup_a, dup_b;
    for (Eigen::Index i = 0; i < iou_dists.rows(); i++)
    {
        for (Eigen::Index j = 0; j < iou_dists.cols(); j++)
        {
            if (iou_dists(i, j) < 0.15)
            {
                int time_a = static_cast<int>(tracks_list_a[i]->frame_id -
                                              tracks_list_a[i]->start_frame);
                int time_b = static_cast<int>(tracks_list_b[j]->frame_id -
                                              tracks_list_b[j]->start_frame);

                // We make an assumption that the longer trajectory is the correct one
                if (time_a > time_b)
                {
                    dup_b.insert(
                            j);// In list b, track with index j is a duplicate
                }
                else
                {
                    dup_a.insert(
                            i);// In list a, track with index i is a duplicate
                }
            }
        }
    }

    // Remove duplicates from the lists
    for (size_t i = 0; i < tracks_list_a.size(); i++)
    {
        if (dup_a.find(i) == dup_a.end())
        {
            result_tracks_a.push_back(tracks_list_a[i]);
        }
    }

    for (size_t i = 0; i < tracks_list_b.size(); i++)
    {
        if (dup_b.find(i) == dup_b.end())
        {
            result_tracks_b.push_back(tracks_list_b[i]);
        }
    }
}

void BoTSORT::_load_params_from_config(const TrackerParams &config)
{
    _reid_enabled = config.reid_enabled;
    _gmc_enabled = config.gmc_enabled;
    _track_high_thresh = config.track_high_thresh;
    _track_low_thresh = config.track_low_thresh;
    _new_track_thresh = config.new_track_thresh;
    _track_buffer = config.track_buffer;
    _match_thresh = config.match_thresh;
    _proximity_thresh = config.proximity_thresh;
    _appearance_thresh = config.appearance_thresh;
    _gmc_method_name = config.gmc_method_name;
    _frame_rate = config.frame_rate;
    _lambda = config.lambda;
}
