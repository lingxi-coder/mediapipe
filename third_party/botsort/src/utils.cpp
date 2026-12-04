#include "utils.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <memory>

#include "lapjv.h"

double lapjv(CostMatrix &cost, std::vector<int> &rowsol,
             std::vector<int> &colsol, bool extend_cost, float cost_limit,
             bool return_cost)
{
    const int n_rows = static_cast<int>(cost.rows());
    const int n_cols = static_cast<int>(cost.cols());
    if (n_rows == 0 || n_cols == 0)
    {
        rowsol.assign(n_rows, -1);
        colsol.assign(n_cols, -1);
        return 0.0;
    }
    if (n_rows != n_cols && !extend_cost)
    {
        std::cout << "set extend_cost=True" << std::endl;
        std::exit(0);
    }

    const bool limited = cost_limit < LONG_MAX;
    const int n = extend_cost || limited ? n_rows + n_cols : n_rows;
    float dummy_cost = 0.0F;
    if (limited)
    {
        // The previous padded matrix stored this cost as float before widening.
        dummy_cost = static_cast<float>(cost_limit / 2.0);
    }
    else if (extend_cost)
    {
        float max_cost = -1.0F;
        for (Eigen::Index i = 0; i < cost.size(); ++i)
        {
            max_cost = std::max(max_cost, cost.data()[i]);
        }
        dummy_cost = max_cost + 1.0F;
    }

    // All dummy rows are identical, as are all dummy columns. Include the
    // first of each in the column-minimum scan to preserve tie order.
    const int distinct_rows = n_rows + (n > n_rows);
    const int distinct_cols = n_cols + (n > n_cols);

    // Materialize the real rows once and share storage for the dummy rows.
    auto storage = std::make_unique_for_overwrite<double[]>(
            static_cast<size_t>(distinct_rows) * n);
    std::vector<const double *> rows(n);
    for (int i = 0; i < n_rows; ++i)
    {
        double *row = storage.get() + static_cast<size_t>(i) * n;
        rows[i] = row;
        for (int j = 0; j < n_cols; ++j)
            row[j] = cost(i, j);
        std::fill(row + n_cols, row + n, dummy_cost);
    }
    if (n > n_rows)
    {
        double *row = storage.get() + static_cast<size_t>(n_rows) * n;
        std::fill(row, row + n_cols, dummy_cost);
        std::fill(row + n_cols, row + n, 0.0);
        std::fill(rows.begin() + n_rows, rows.end(), row);
    }

    std::vector<int> x(n), y(n);
    if (lapjv_internal(n, rows.data(), x.data(), y.data(), distinct_rows,
                       distinct_cols) != 0)
    {
        std::cout << "Calculate Wrong!" << std::endl;
        std::exit(0);
    }

    rowsol.resize(n_rows);
    colsol.resize(n_cols);
    double total_cost = 0.0;
    for (int i = 0; i < n_rows; ++i)
    {
        rowsol[i] = x[i] < n_cols ? x[i] : -1;
        if (return_cost && rowsol[i] >= 0)
            total_cost += rows[i][rowsol[i]];
    }
    for (int j = 0; j < n_cols; ++j)
        colsol[j] = y[j] < n_rows ? y[j] : -1;
    return total_cost;
}
