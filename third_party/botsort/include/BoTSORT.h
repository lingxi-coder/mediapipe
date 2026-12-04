#pragma once

#include <string>
#include <variant>
#include <vector>

#include "GlobalMotionCompensation.h"
#include "GmcParams.h"
#include "ReID.h"
#include "ReIDParams.h"
#include "TrackerParams.h"
#include "track.h"

template<typename T>
using Config = std::variant<T, std::string, std::monostate>;

class BoTSORT
{
public:
    explicit BoTSORT(const Config<TrackerParams> &tracker_config,
                     const Config<GMC_Params> &gmc_config = {},
                     const Config<ReIDParams> &reid_config = {},
                     const std::string &reid_onnx_model_path = "");

    ~BoTSORT() = default;


    /**
     * @brief Track the objects in the frame
     * 
     * @param detections Detections in the frame
     * @param frame Frame
     * @return std::vector<std::shared_ptr<Track>> 
     */
    std::vector<std::shared_ptr<Track>>
    track(const std::vector<Detection> &detections, const cv::Mat &frame);

    // Advances prediction and GMC without running association. This is used
    // for scheduler SKIP frames, where an empty detection list is not negative
    // evidence.
    std::vector<std::shared_ptr<Track>>
    predict_only(const cv::Mat &frame);

    // Prediction without image features or global motion compensation.
    std::vector<std::shared_ptr<Track>> predict_only();

    // Runs one association pass over the complete tracker pool. Unmatched
    // active/unconfirmed tracks are transitioned only when their predicted
    // center lies in observed_rois; association itself is never partitioned
    // by tile.
    std::vector<std::shared_ptr<Track>> track_observed(
            const std::vector<Detection> &detections, const cv::Mat &frame,
            const std::vector<cv::Rect> &observed_rois);

    // Associates detections using only frame geometry when GMC and ReID are off.
    std::vector<std::shared_ptr<Track>> track_observed(
            const std::vector<Detection> &detections, const cv::Size &frame_size,
            const std::vector<cv::Rect> &observed_rois);


private:
    /**
     * @brief Extract visual features from the given frame and bounding box
     * 
     * @param frame Input frame
     * @param bbox_tlwh Bounding box (top, left, width, height)
     * @return FeatureVector Extracted visual features
     */
    FeatureVector _extract_features(const cv::Mat &frame,
                                    const cv::Rect_<float> &bbox_tlwh);

    /**
     * @brief Merge the given track lists
     * 
     * @param tracks_list_a Track list a
     * @param tracks_list_b Track list b
     * @return std::vector<std::shared_ptr<Track>> Merged track list
     */
    static std::vector<std::shared_ptr<Track>>
    _merge_track_lists(std::vector<std::shared_ptr<Track>> &tracks_list_a,
                       std::vector<std::shared_ptr<Track>> &tracks_list_b);


    /**
     * @brief Remove tracks from the given track list
     * 
     * @param tracks_list List from which tracks are to be removed
     * @param tracks_to_remove Subset of tracks to be removed
     * @return std::vector<std::shared_ptr<Track>> Track list after removing tracks
     */
    static std::vector<std::shared_ptr<Track>>
    _remove_from_list(std::vector<std::shared_ptr<Track>> &tracks_list,
                      std::vector<std::shared_ptr<Track>> &tracks_to_remove);


    /**
     * @brief Rectify track lists
     *  For any 2 tracks from lists a and b having IoU overlap < 0.15,
     *  the track with smaller history is considered as a false positive and removed
     * 
     * @param result_tracks_a Output track list a after rectification
     * @param result_tracks_b Output track list b after rectification
     * @param tracks_list_a Input track list a
     * @param tracks_list_b Input track list b
     */
    static void _remove_duplicate_tracks(
            std::vector<std::shared_ptr<Track>> &result_tracks_a,
            std::vector<std::shared_ptr<Track>> &result_tracks_b,
            std::vector<std::shared_ptr<Track>> &tracks_list_a,
            std::vector<std::shared_ptr<Track>> &tracks_list_b);

    /**
     * @brief Load tracker parameters from the given config
     * 
     * @param config Configuration to load
     */
    void _load_params_from_config(const TrackerParams &config);

    static bool _center_is_observed(const std::shared_ptr<Track> &track,
                                    const std::vector<cv::Rect> &observed_rois,
                                    const cv::Size &frame_size);
    std::vector<std::shared_ptr<Track>> _predict_only(const cv::Mat *frame);
    std::vector<std::shared_ptr<Track>> _track_observed(
            const std::vector<Detection> &detections, const cv::Size &frame_size,
            const std::vector<cv::Rect> &observed_rois, const cv::Mat *frame);
    CostMatrix _association_distances(
            const std::vector<std::shared_ptr<Track>> &tracks,
            const std::vector<std::shared_ptr<Track>> &detections) const;
    void _predict_tracks(
            const cv::Mat *frame, const std::vector<Detection> &detections,
            std::vector<std::shared_ptr<Track>> *tracks_pool,
            std::vector<std::shared_ptr<Track>> *unconfirmed_tracks);
    std::vector<cv::Rect_<float>> _foreground_boxes(
            const std::vector<Detection> &detections,
            const std::vector<std::shared_ptr<Track>> &tracks_pool,
            const std::vector<std::shared_ptr<Track>> &unconfirmed_tracks)
            const;
    void _expire_lost_tracks(std::vector<std::shared_ptr<Track>> *removed_tracks);
    std::vector<std::shared_ptr<Track>> _output_tracks() const;

private:
    std::string _gmc_method_name;
    bool _reid_enabled, _gmc_enabled;
    uint8_t _track_buffer, _frame_rate, _buffer_size, _max_time_lost;
    float _track_high_thresh, _track_low_thresh, _new_track_thresh,
            _match_thresh, _proximity_thresh, _appearance_thresh, _lambda;
    unsigned int _frame_id;

    std::vector<std::shared_ptr<Track>> _tracked_tracks;
    std::vector<std::shared_ptr<Track>> _lost_tracks;

    std::unique_ptr<KalmanFilter> _kalman_filter;
    std::unique_ptr<GlobalMotionCompensation> _gmc_algo;
    std::unique_ptr<ReIDModel> _reid_model;
};
