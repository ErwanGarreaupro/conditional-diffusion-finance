#include "FinancialDataset.hpp"
#include "VPSchedule.hpp"
#include "NoisePredictor.hpp"
#include "DiffusionTrainer.hpp"
#include "ReverseDiffusion.hpp"

#include <torch/torch.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <map>
#include <sstream>

// ======================================================
// VOLATILITY COMPUTATION
// ======================================================

torch::Tensor computeVolatility(const torch::Tensor& prices)
{
    const auto horizon = prices.size(1);

    auto differences =
        prices.slice(1, 1, horizon)
        - prices.slice(1, 0, horizon - 1);

    return differences.std(1, true);
}

// ======================================================
// LOAD DYNAMIC REGIME PROBABILITIES
// ======================================================

std::map<std::string, double> loadRegimeWeights(
    const std::string& filename
)
{
    std::ifstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Cannot open regime weights file: " + filename
        );
    }

    std::map<std::string, double> weights;

    std::string line;

    // Skip CSV header
    std::getline(file, line);

    while (std::getline(file, line))
    {
        if (line.empty())
        {
            continue;
        }

        std::stringstream ss(line);

        std::string date;
        std::string turbulence_score;
        std::string rho_string;

        if (!std::getline(ss, date, ',') ||
            !std::getline(ss, turbulence_score, ',') ||
            !std::getline(ss, rho_string, ','))
        {
            throw std::runtime_error(
                "Invalid regime weights CSV row: " + line
            );
        }

        const double rho = std::stod(rho_string);

        if (!std::isfinite(rho) || rho < 0.0 || rho > 1.0)
        {
            throw std::runtime_error(
                "Invalid regime probability for " + date
            );
        }

        if (!weights.emplace(date, rho).second)
        {
            throw std::runtime_error(
                "Duplicate regime probability for " + date
            );
        }
    }

    if (weights.empty())
    {
        throw std::runtime_error(
            "Empty regime weights file"
        );
    }

    return weights;
}

// ======================================================
// MAIN
// ======================================================

int main()
{
    try
    {
        // ======================================================
        // CONFIGURATION
        // ======================================================

        const std::string csv_path =
            "france_day_ahead_daily.csv";

        const std::string rte_csv_path =
            "RTE_eCO2mix_moyennes_journalieres_2023_2025.csv";

        const std::string regime_weights_path =
            "regime_weights_2025.csv";

        const std::string training_cutoff =
            "2025-01-01";

        const std::string backtest_end =
            "2025-12-31";

        const std::string output_path =
            "electricity_dynamic_backtest_2025.csv";

        const std::string calm_output_path =
            "electricity_dynamic_calm_2025.csv";

        const std::string turbulent_output_path =
            "electricity_dynamic_turbulent_2025.csv";

        const std::string diagnostics_output_path =
            "electricity_dynamic_diagnostics_2025.csv";

        const std::int64_t lookback = 60;
        const std::int64_t rte_lookback = 7;
        const std::int64_t horizon = 7;

        const std::int64_t rte_features_per_day = 4;
        const std::int64_t calendar_features_per_day = 4;

        const std::int64_t context_size =
            lookback
            + rte_lookback * rte_features_per_day
            + calendar_features_per_day * horizon;

        const std::int64_t n_scenarios = 1000;

        const double validation_fraction = 0.2;

        const double volatility_threshold = 19.61353849;

        // ======================================================
        // LOAD LOGISTIC REGIME WEIGHTS
        // ======================================================

        const auto regime_weights =
            loadRegimeWeights(regime_weights_path);

        std::cout
            << "\n========== REGIME PROBABILITIES ==========\n"
            << "Weights file: " << regime_weights_path << "\n"
            << "Loaded probabilities: "
            << regime_weights.size() << "\n";

        // ======================================================
        // NETWORK CONFIGURATION
        // ======================================================

        NetworkConfig network_config;

        network_config.context_size = context_size;
        network_config.horizon = horizon;
        network_config.hidden_layers = {128, 128};

        // ======================================================
        // DIFFUSION CONFIGURATION
        // ======================================================

        VPSchedule schedule(0.1, 20.0);

        TrainingConfig training_config;

        training_config.batch_size = 128;
        training_config.epochs = 100;
        training_config.learning_rate = 1e-3;
        training_config.weight_decay = 1e-3;
        training_config.delta = 1e-4;

        SamplingConfig sampling_config;

        sampling_config.n_steps = 1000;
        sampling_config.delta = 1e-3;
        sampling_config.horizon = horizon;

        // ======================================================
        // DATASET
        // ======================================================

        FinancialDataset dataset(
            csv_path,
            rte_csv_path
        );

        dataset.load();

        auto data = dataset.prepareTrainingData(
            training_cutoff,
            lookback,
            horizon,
            validation_fraction
        );

        if (data.context_train.dim() != 2 ||
            data.y0_train.dim() != 2 ||
            data.context_val.dim() != 2 ||
            data.y0_val.dim() != 2 ||
            data.context_train.size(1) != context_size ||
            data.context_val.size(1) != context_size ||
            data.y0_train.size(1) != horizon ||
            data.y0_val.size(1) != horizon ||
            data.context_train.size(0) != data.y0_train.size(0) ||
            data.context_val.size(0) != data.y0_val.size(0))
        {
            throw std::runtime_error(
                "Invalid electricity dataset dimensions"
            );
        }

        std::cout
            << "\n========== ELECTRICITY DATASET ==========\n"
            << "Market: France Day-Ahead\n"
            << "Unit: EUR/MWh\n"
            << "Training cutoff: " << training_cutoff << "\n"
            << "Price lookback: " << lookback << "\n"
            << "RTE lookback: " << rte_lookback << "\n"
            << "Forecast horizon: " << horizon << "\n"
            << "Context size: " << context_size << "\n"
            << "Network input size: "
            << context_size + horizon + 1 << "\n"
            << "Training mean: " << data.mean << "\n"
            << "Training std: " << data.std_dev << "\n"
            << "Training windows: "
            << data.y0_train.size(0) << "\n"
            << "Validation windows: "
            << data.y0_val.size(0) << "\n";

        // ======================================================
        // MARKET REGIME CLASSIFICATION
        // ======================================================

        // Compute volatility on original prices in EUR/MWh.

        auto train_prices =
            dataset.denormalize(data.y0_train);

        auto val_prices =
            dataset.denormalize(data.y0_val);

        auto train_volatility =
            computeVolatility(train_prices);

        auto val_volatility =
            computeVolatility(val_prices);

        if (!torch::isfinite(train_volatility).all().item<bool>() ||
            !torch::isfinite(val_volatility).all().item<bool>())
        {
            throw std::runtime_error(
                "Invalid target volatility"
            );
        }

        // Classification masks

        auto train_calm_mask =
            train_volatility <= volatility_threshold;

        auto train_turbulent_mask =
            train_volatility > volatility_threshold;

        auto val_calm_mask =
            val_volatility <= volatility_threshold;

        auto val_turbulent_mask =
            val_volatility > volatility_threshold;

        // ======================================================
        // CALM DATASET
        // ======================================================

        auto y0_train_calm =
            data.y0_train.index({train_calm_mask});

        auto context_train_calm =
            data.context_train.index({train_calm_mask});

        auto y0_val_calm =
            data.y0_val.index({val_calm_mask});

        auto context_val_calm =
            data.context_val.index({val_calm_mask});

        // ======================================================
        // TURBULENT DATASET
        // ======================================================

        auto y0_train_turbulent =
            data.y0_train.index({train_turbulent_mask});

        auto context_train_turbulent =
            data.context_train.index({train_turbulent_mask});

        auto y0_val_turbulent =
            data.y0_val.index({val_turbulent_mask});

        auto context_val_turbulent =
            data.context_val.index({val_turbulent_mask});

        // ======================================================
        // REGIME DIAGNOSTICS
        // ======================================================

        if (y0_train_calm.size(0) == 0 ||
            y0_train_turbulent.size(0) == 0 ||
            y0_val_calm.size(0) == 0 ||
            y0_val_turbulent.size(0) == 0)
        {
            throw std::runtime_error(
                "Empty regime dataset"
            );
        }

        std::cout
            << "\n========== MARKET REGIMES ==========\n"

            << "Volatility threshold: "
            << volatility_threshold << " EUR/MWh\n"

            << "Calm training windows: "
            << y0_train_calm.size(0) << "\n"

            << "Turbulent training windows: "
            << y0_train_turbulent.size(0) << "\n"

            << "Calm validation windows: "
            << y0_val_calm.size(0) << "\n"

            << "Turbulent validation windows: "
            << y0_val_turbulent.size(0) << "\n"

            << "Mean calm training volatility: "
            << train_volatility
                .index({train_calm_mask})
                .mean().item<double>()
            << "\n"

            << "Mean turbulent training volatility: "
            << train_volatility
                .index({train_turbulent_mask})
                .mean().item<double>()
            << "\n";

        // ======================================================
        // CALM DIFFUSION MODEL
        // ======================================================

        torch::manual_seed(42);

        NoisePredictor model_calm(network_config);

        DiffusionTrainer trainer_calm(
            schedule,
            training_config
        );

        std::cout
            << "\n========== TRAINING CALM MODEL ==========\n";

        trainer_calm.train(
            model_calm,
            y0_train_calm,
            context_train_calm,
            y0_val_calm,
            context_val_calm
        );

        model_calm->eval();

        // ======================================================
        // TURBULENT DIFFUSION MODEL
        // ======================================================

        torch::manual_seed(43);

        NoisePredictor model_turbulent(network_config);

        DiffusionTrainer trainer_turbulent(
            schedule,
            training_config
        );

        std::cout
            << "\n========== TRAINING TURBULENT MODEL ==========\n";

        trainer_turbulent.train(
            model_turbulent,
            y0_train_turbulent,
            context_train_turbulent,
            y0_val_turbulent,
            context_val_turbulent
        );

        model_turbulent->eval();

        // ======================================================
        // REVERSE DIFFUSION
        // ======================================================

        torch::manual_seed(123);

        ReverseDiffusion sampler(
            schedule,
            sampling_config
        );

        // ======================================================
        // BACKTEST CONFIGURATION
        // ======================================================

        const auto& all_dates = dataset.dates();

        const std::size_t first_index =
            dataset.findDateIndex(training_cutoff);

        const std::size_t last_index =
            dataset.findDateIndex(backtest_end);

        const std::size_t H =
            static_cast<std::size_t>(horizon);

        // ======================================================
        // CHECK REGIME PROBABILITIES
        // ======================================================

        for (
            std::size_t index = first_index;
            index + H - 1 <= last_index;
            index += H
        )
        {
            if (regime_weights.find(all_dates[index]) ==
                regime_weights.end())
            {
                throw std::runtime_error(
                    "Missing regime probability for "
                    + all_dates[index]
                );
            }
        }

        // ======================================================
        // OUTPUT FILES
        // ======================================================

        std::ofstream output(output_path);

        std::ofstream output_calm(calm_output_path);

        std::ofstream output_turbulent(turbulent_output_path);

        std::ofstream diagnostics(diagnostics_output_path);

        if (!output.is_open() ||
            !output_calm.is_open() ||
            !output_turbulent.is_open() ||
            !diagnostics.is_open())
        {
            throw std::runtime_error(
                "Cannot create backtest CSV files"
            );
        }

        // ======================================================
        // CSV HEADERS
        // ======================================================

        auto writeHeader = [&](std::ofstream& file)
        {
            file << std::setprecision(12)
                 << "PredictionDate,Scenario";

            for (std::int64_t day = 1; day <= horizon; ++day)
            {
                file << ",Day_" << day;
            }

            file << "\n";
        };

        writeHeader(output);
        writeHeader(output_calm);
        writeHeader(output_turbulent);

        diagnostics
            << std::setprecision(12)
            << "PredictionDate,"
            << "Rho,"
            << "WeightCalm,"
            << "WeightTurbulent,"
            << "NCalm,"
            << "NTurbulent,"
            << "CalmVolatility,"
            << "TurbulentVolatility,"
            << "MixtureVolatility,"
            << "CalmConsistency,"
            << "TurbulentConsistency\n";

        // ======================================================
        // CSV EXPORT FUNCTION
        // ======================================================

        auto writeScenarios = [&](
            std::ofstream& file,
            const std::string& date,
            const torch::Tensor& scenarios
        )
        {
            auto paths = scenarios
                .to(torch::kCPU, torch::kFloat32)
                .contiguous();

            if (paths.dim() != 2 ||
                paths.size(1) != horizon)
            {
                throw std::runtime_error(
                    "Invalid scenario tensor shape"
                );
            }

            if (paths.size(0) == 0)
            {
                return;
            }

            auto accessor = paths.accessor<float, 2>();

            for (
                std::int64_t scenario = 0;
                scenario < paths.size(0);
                ++scenario
            )
            {
                file << date
                     << ","
                     << scenario + 1;

                for (
                    std::int64_t day = 0;
                    day < horizon;
                    ++day
                )
                {
                    file << ","
                         << accessor[scenario][day];
                }

                file << "\n";
            }
        };

        // ======================================================
        // DYNAMIC REGIME BACKTEST
        // ======================================================

        std::cout
            << "\n========== DYNAMIC REGIME BACKTEST 2025 ==========\n"
            << "Forecast horizon: " << horizon << "\n"
            << "Context size: " << context_size << "\n"
            << "Scenarios per forecast: " << n_scenarios << "\n";

        std::size_t n_forecasts = 0;

        std::int64_t total_calm_scenarios = 0;
        std::int64_t total_turbulent_scenarios = 0;

        double sum_rho = 0.0;

        double sum_calm_volatility = 0.0;
        double sum_turbulent_volatility = 0.0;
        double sum_mixture_volatility = 0.0;

        double sum_calm_consistency = 0.0;
        double sum_turbulent_consistency = 0.0;

        for (
            std::size_t index = first_index;
            index + H - 1 <= last_index;
            index += H
        )
        {
            const std::string current_date =
                all_dates[index];

            // ==============================================
            // DYNAMIC LOGISTIC GATING
            // ==============================================

            const double rho =
                regime_weights.at(current_date);

            const double weight_calm =
                1.0 - rho;

            const double weight_turbulent =
                rho;

            const std::int64_t n_turbulent =
                static_cast<std::int64_t>(
                    std::llround(
                        weight_turbulent * n_scenarios
                    )
                );

            const std::int64_t n_calm =
                n_scenarios - n_turbulent;

            std::cout
                << "\n----------------------------------------\n"
                << "Forecast date: " << current_date << "\n"
                << "Turbulence probability: " << rho << "\n"
                << "Calm weight: " << weight_calm << "\n"
                << "Turbulent weight: "
                << weight_turbulent << "\n"
                << "Calm scenarios: " << n_calm << "\n"
                << "Turbulent scenarios: "
                << n_turbulent << "\n";

            // ==============================================
            // COMMON MARKET CONTEXT
            // ==============================================

            auto context = dataset.getContext(
                current_date,
                lookback,
                horizon
            );

            if (context.dim() != 2 ||
                context.size(0) != 1 ||
                context.size(1) != context_size)
            {
                throw std::runtime_error(
                    "Invalid prediction context shape"
                );
            }

            torch::Tensor normalized_calm;
            torch::Tensor normalized_turbulent;

            // ==============================================
            // SCENARIO GENERATION
            // ==============================================

            {
                torch::NoGradGuard no_grad;

                if (n_calm > 0)
                {
                    auto calm_contexts =
                        context.repeat({n_calm, 1});

                    normalized_calm = sampler.sample(
                        model_calm,
                        calm_contexts
                    );
                }
                else
                {
                    normalized_calm = torch::empty(
                        {0, horizon},
                        context.options()
                    );
                }

                if (n_turbulent > 0)
                {
                    auto turbulent_contexts =
                        context.repeat({n_turbulent, 1});

                    normalized_turbulent = sampler.sample(
                        model_turbulent,
                        turbulent_contexts
                    );
                }
                else
                {
                    normalized_turbulent = torch::empty(
                        {0, horizon},
                        context.options()
                    );
                }
            }

            // ==============================================
            // DENORMALIZATION
            // ==============================================

            auto scenarios_calm =
                dataset.denormalize(normalized_calm);

            auto scenarios_turbulent =
                dataset.denormalize(normalized_turbulent);

            if (scenarios_calm.dim() != 2 ||
                scenarios_calm.size(0) != n_calm ||
                scenarios_calm.size(1) != horizon ||
                scenarios_turbulent.dim() != 2 ||
                scenarios_turbulent.size(0) != n_turbulent ||
                scenarios_turbulent.size(1) != horizon)
            {
                throw std::runtime_error(
                    "Invalid regime scenario dimensions"
                );
            }

            // ==============================================
            // CONVEX MIXTURE OF DISTRIBUTIONS
            // ==============================================

            // p(Y|c) = (1-rho)*p_calm(Y|c)
            //          + rho*p_turbulent(Y|c)

            auto scenarios_mixture = torch::cat(
                {
                    scenarios_calm,
                    scenarios_turbulent
                },
                0
            );

            if (scenarios_mixture.dim() != 2 ||
                scenarios_mixture.size(0) != n_scenarios ||
                scenarios_mixture.size(1) != horizon)
            {
                throw std::runtime_error(
                    "Invalid mixture scenario dimensions"
                );
            }

            if (!torch::isfinite(scenarios_mixture)
                    .all().item<bool>())
            {
                throw std::runtime_error(
                    "Non-finite generated scenarios"
                );
            }

            // ==============================================
            // VOLATILITY DIAGNOSTICS
            // ==============================================

            double mean_calm_vol = 0.0;
            double mean_turbulent_vol = 0.0;

            double calm_consistency = 0.0;
            double turbulent_consistency = 0.0;

            if (n_calm > 0)
            {
                auto calm_volatility =
                    computeVolatility(scenarios_calm);

                mean_calm_vol =
                    calm_volatility.mean().item<double>();

                calm_consistency =
                    (calm_volatility <= volatility_threshold)
                        .to(torch::kFloat32)
                        .mean().item<double>();

                sum_calm_volatility +=
                    calm_volatility.sum().item<double>();

                sum_calm_consistency +=
                    calm_consistency * n_calm;

                std::cout
                    << "Calm mean volatility: "
                    << mean_calm_vol << "\n"
                    << "Calm regime consistency: "
                    << 100.0 * calm_consistency << "%\n";
            }

            if (n_turbulent > 0)
            {
                auto turbulent_volatility =
                    computeVolatility(scenarios_turbulent);

                mean_turbulent_vol =
                    turbulent_volatility.mean().item<double>();

                turbulent_consistency =
                    (turbulent_volatility > volatility_threshold)
                        .to(torch::kFloat32)
                        .mean().item<double>();

                sum_turbulent_volatility +=
                    turbulent_volatility.sum().item<double>();

                sum_turbulent_consistency +=
                    turbulent_consistency * n_turbulent;

                std::cout
                    << "Turbulent mean volatility: "
                    << mean_turbulent_vol << "\n"
                    << "Turbulent regime consistency: "
                    << 100.0 * turbulent_consistency << "%\n";
            }

            auto mixture_volatility =
                computeVolatility(scenarios_mixture);

            const double mean_mixture_vol =
                mixture_volatility.mean().item<double>();

            sum_mixture_volatility +=
                mean_mixture_vol;

            std::cout
                << "Mixture mean volatility: "
                << mean_mixture_vol << "\n";

            // ==============================================
            // EXPORT SCENARIOS
            // ==============================================

            writeScenarios(
                output,
                current_date,
                scenarios_mixture
            );

            writeScenarios(
                output_calm,
                current_date,
                scenarios_calm
            );

            writeScenarios(
                output_turbulent,
                current_date,
                scenarios_turbulent
            );

            // ==============================================
            // EXPORT DIAGNOSTICS
            // ==============================================

            diagnostics
                << current_date << ","
                << rho << ","
                << weight_calm << ","
                << weight_turbulent << ","
                << n_calm << ","
                << n_turbulent << ",";

            if (n_calm > 0)
            {
                diagnostics << mean_calm_vol;
            }

            diagnostics << ",";

            if (n_turbulent > 0)
            {
                diagnostics << mean_turbulent_vol;
            }

            diagnostics
                << ","
                << mean_mixture_vol
                << ",";

            if (n_calm > 0)
            {
                diagnostics << calm_consistency;
            }

            diagnostics << ",";

            if (n_turbulent > 0)
            {
                diagnostics << turbulent_consistency;
            }

            diagnostics << "\n";

            // ==============================================
            // UPDATE GLOBAL STATISTICS
            // ==============================================

            ++n_forecasts;

            total_calm_scenarios += n_calm;

            total_turbulent_scenarios += n_turbulent;

            sum_rho += rho;

            std::cout
                << "Generated: "
                << n_scenarios << " scenarios\n"
                << "Forecast number: "
                << n_forecasts << "\n";
        }

        // ======================================================
        // CLOSE OUTPUT FILES
        // ======================================================

        output.close();
        output_calm.close();
        output_turbulent.close();
        diagnostics.close();

        if (!output ||
            !output_calm ||
            !output_turbulent ||
            !diagnostics)
        {
            throw std::runtime_error(
                "Error writing backtesting CSV files"
            );
        }

        if (n_forecasts == 0)
        {
            throw std::runtime_error(
                "No forecasts generated"
            );
        }

        // ======================================================
        // FINAL RESULTS
        // ======================================================

        std::cout
            << "\n========== BACKTEST COMPLETED ==========\n"

            << "Forecast dates: "
            << n_forecasts << "\n"

            << "Scenarios per forecast: "
            << n_scenarios << "\n"

            << "Total scenarios: "
            << n_forecasts * n_scenarios << "\n"

            << "Total calm scenarios: "
            << total_calm_scenarios << "\n"

            << "Total turbulent scenarios: "
            << total_turbulent_scenarios << "\n"

            << "\nAverage turbulence probability: "
            << sum_rho / n_forecasts << "\n";

        if (total_calm_scenarios > 0)
        {
            std::cout
                << "Average calm volatility: "
                << sum_calm_volatility
                    / total_calm_scenarios
                << "\n"

                << "Global calm consistency: "
                << 100.0 * sum_calm_consistency
                    / total_calm_scenarios
                << "%\n";
        }

        if (total_turbulent_scenarios > 0)
        {
            std::cout
                << "Average turbulent volatility: "
                << sum_turbulent_volatility
                    / total_turbulent_scenarios
                << "\n"

                << "Global turbulent consistency: "
                << 100.0 * sum_turbulent_consistency
                    / total_turbulent_scenarios
                << "%\n";
        }

        std::cout
            << "Average mixture volatility: "
            << sum_mixture_volatility / n_forecasts << "\n"

            << "\nMixture output: "
            << output_path << "\n"

            << "Calm output: "
            << calm_output_path << "\n"

            << "Turbulent output: "
            << turbulent_output_path << "\n"

            << "Diagnostics output: "
            << diagnostics_output_path << "\n";
    }

    catch (const std::exception& e)
    {
        std::cerr
            << "\nError: "
            << e.what()
            << "\n";

        return 1;
    }

    return 0;
}