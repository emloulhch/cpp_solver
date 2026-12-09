#include "solver.hpp"

#include <exception>
#include <iostream>

int main() {
    try {
        mp::Orchestrator orchestrator;

        mp::SolveOptions options;
        options.time_limit_s = 30.0;
        options.mip_rel_gap = 1e-6;
        options.verbose = false;

        bool all_ok = true;

        auto solve_and_display = [&](const mp::Model& model) {
            const auto result = orchestrator.solve(
                model,
                options
            );

            mp::print_result(std::cout, result);

            all_ok =
                all_ok &&
                result.stop == mp::StopReason::Converged &&
                result.native_success &&
                result.primal.feasible;
        };

        // LP puis MILP :
        //
        // min -3x - 2y
        // x + y <= 4
        // 2x + y <= 5.5
        // x, y >= 0
        //
        // LP   : x=1.5, y=2.5, objectif=-9.5
        // MILP : x=1,   y=3,   objectif=-9
        for (bool integer : {false, true}) {
            mp::Model model;

            const auto type = integer
                ? mp::VariableType::Integer
                : mp::VariableType::Continuous;

            const auto x = model.variable(
                "x", 0.0, mp::INF, type
            );

            const auto y = model.variable(
                "y", 0.0, mp::INF, type
            );

            model.minimize(-3.0 * x - 2.0 * y);

            model.subject_to(
                x + y,
                -mp::INF,
                4.0
            );

            model.subject_to(
                2.0 * x + y,
                -mp::INF,
                5.5
            );

            solve_and_display(model);
        }

        // NLP lisse :
        //
        // min (z-2)^2
        // z^2 <= 2
        // 0 <= z <= 3
        //
        // Solution attendue : z=sqrt(2).
        mp::Model nlp;

        const auto z = nlp.variable(
            "z",
            0.0,
            3.0,
            mp::VariableType::Continuous,
            0.5
        );

        nlp.minimize((z - 2.0) * (z - 2.0));

        nlp.subject_to(
            z * z,
            -mp::INF,
            2.0
        );

        solve_and_display(nlp);

        // Exemple de maximisation.
        mp::Model maximization;

        const auto w = maximization.variable(
            "w",
            0.0,
            4.0
        );

        maximization.maximize(3.0 * w + 7.0);

        solve_and_display(maximization);

        return all_ok ? 0 : 1;

    } catch (const std::exception& error) {
        std::cerr << "Erreur: " << error.what() << '\n';
        return 1;
    }
}
