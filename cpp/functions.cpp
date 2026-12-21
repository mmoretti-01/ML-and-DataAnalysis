#include "functions.h"

#include <cmath>

int rolling_volatility(const double* returns, int length, int window, double* output)
{
    int output_length = length - window + 1;
    double return_sum = 0.0;
    double squared_return_sum = 0.0;

    for (int j = 0; j < window; ++j)
    {
        return_sum += returns[j];
        squared_return_sum += returns[j] * returns[j];
    }

    for (int start = 0; start < output_length; ++start)
    {
        output[start] = std::sqrt((squared_return_sum - return_sum * return_sum / window) / (window - 1));

        if (start < output_length - 1)
        {
            double old_return = returns[start];
            double new_return = returns[start + window];

            return_sum += new_return - old_return;
            squared_return_sum += new_return * new_return - old_return * old_return;
        }
    }

    return output_length;
}

int rolling_semivolatility(const double* returns, int length, int window, int positive, double* output)
{
    int output_length = length - window + 1;
    double squared_return_sum = 0.0;

    for (int j = 0; j < window; ++j)
    {
        double value = returns[j];

        if (positive == 1 && value > 0)
        {
            squared_return_sum += value * value;
        }

        if (positive == 0 && value < 0)
        {
            squared_return_sum += value * value;
        }
    }

    for (int start = 0; start < output_length; ++start)
    {
        output[start] = std::sqrt(squared_return_sum / window);

        if (start < output_length - 1)
        {
            double old_return = returns[start];
            double new_return = returns[start + window];
            double old_squared_return = 0.0;
            double new_squared_return = 0.0;

            if (positive == 1 && old_return > 0)
            {
                old_squared_return = old_return * old_return;
            }

            if (positive == 0 && old_return < 0)
            {
                old_squared_return = old_return * old_return;
            }

            if (positive == 1 && new_return > 0)
            {
                new_squared_return = new_return * new_return;
            }

            if (positive == 0 && new_return < 0)
            {
                new_squared_return = new_return * new_return;
            }

            squared_return_sum += new_squared_return - old_squared_return;
        }
    }

    return output_length;
}

int rolling_correlation(const double* first_returns, const double* second_returns, int length, int window, double* output)
{
    int output_length = length - window + 1;
    double first_sum = 0.0;
    double second_sum = 0.0;
    double first_squared_sum = 0.0;
    double second_squared_sum = 0.0;
    double product_sum = 0.0;

    for (int j = 0; j < window; ++j)
    {
        double first_value = first_returns[j];
        double second_value = second_returns[j];

        first_sum += first_value;
        second_sum += second_value;
        first_squared_sum += first_value * first_value;
        second_squared_sum += second_value * second_value;
        product_sum += first_value * second_value;
    }

    for (int start = 0; start < output_length; ++start)
    {
        double numerator = window * product_sum - first_sum * second_sum;
        double first_variance_sum = window * first_squared_sum - first_sum * first_sum;
        double second_variance_sum = window * second_squared_sum - second_sum * second_sum;
        output[start] = numerator / std::sqrt(first_variance_sum * second_variance_sum);

        if (start < output_length - 1)
        {
            double old_first = first_returns[start];
            double old_second = second_returns[start];
            double new_first = first_returns[start + window];
            double new_second = second_returns[start + window];

            first_sum += new_first - old_first;
            second_sum += new_second - old_second;
            first_squared_sum += new_first * new_first - old_first * old_first;
            second_squared_sum += new_second * new_second - old_second * old_second;
            product_sum += new_first * new_second - old_first * old_second;
        }
    }

    return output_length;
}
