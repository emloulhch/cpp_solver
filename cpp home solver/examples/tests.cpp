#include "solver.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void expect_solution(
    const mp::Result& result,
    mp::ProblemKind expected_kind,
    double expected_objective,
    double tolerance = 1e-5
) {
    if (result.kind != expected_kind ||
        result.stop != mp::StopReason::Converged ||
        !result.native_success ||
        !result.primal.feasible) {
        std::ostringstream diagnostic;
        mp::print_result(diagnostic, result);

        throw std::runtime_error(
            "Resolution inattendue:\n" + diagnostic.str()
        );
    }

    const double objective =
        static_cast<double>(result.objective);

    require(
        std::isfinite(objective) &&
        std::abs(objective - expected_objective) <= tolerance,
        "Valeur de l'objectif incorrecte"
    );
}

} // namespace

int main() {
    int passed = 0;
    int failed = 0;

    auto run = [&](
        const std::string& name,
        auto test
    ) {
        try {
            test();

            ++passed;
            std::cout << "[OK] " << name << '\n';

        } catch (const std::exception& error) {
            ++failed;

            std::cerr
                << "[ECHEC] " << name
                << "\n" << error.what()
                << "\n\n";
        }
    };

    mp::Orchestrator orchestrator;

    run("Classification des statuts", [] {
        using K = mp::ProblemKind;
        using S = mp::StopReason;

        require(
            mp::normalize_stop(
                "Optimal", K::LP, false
            ) == S::Converged,
            "Statut Optimal"
        );

        require(
            mp::normalize_stop(
                "kHighsModelStatusOptimal", K::LP, false
            ) == S::Converged,
            "Statut enum HiGHS"
        );

        require(
            mp::normalize_stop(
                "7", K::MILP, false
            ) == S::Converged,
            "Statut numerique HiGHS"
        );

        require(
            mp::normalize_stop(
                "Time limit reached", K::MILP, false
            ) == S::TimeLimit,
            "Limite de temps HiGHS"
        );

        require(
            mp::normalize_stop(
                "Maximum_CpuTime_Exceeded", K::NLP, false
            ) == S::TimeLimit,
            "Limite de temps Ipopt"
        );

        require(
            mp::normalize_stop(
                "Maximum_Iterations_Exceeded", K::NLP, false
            ) == S::IterationLimit,
            "Limite d'iterations"
        );

        require(
            mp::normalize_stop(
                "Infeasible", K::LP, false
            ) == S::Infeasible,
            "Infaisabilite LP"
        );

        require(
            mp::normalize_stop(
                "Infeasible_Problem_Detected",
                K::NLP,
                false
            ) == S::LocalInfeasibility,
            "Infeasibilite locale NLP"
        );

        require(
            mp::normalize_stop(
                "Diverging_Iterates", K::NLP, false
            ) == S::NumericalFailure,
            "Une divergence ne prouve pas la non-bornitude"
        );

        require(
            mp::normalize_stop(
                "statut_inconnu",
                K::LP,
                false,
                "SOLVER_RET_LIMITED"
            ) == S::OtherLimit,
            "Repli sur le statut unifie"
        );

        require(
            mp::normalize_stop(
                "statut_inconnu", K::LP, false
            ) == S::Unknown,
            "Statut non reconnu"
        );
    });

    run("Validation des bornes a la construction", [] {
        mp::Model model;
        bool rejected = false;

        try {
            model.variable("x", 2.0, 1.0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected, "Bornes incoherentes acceptees");
    });

    run("Rejet des noms dupliques", [] {
        mp::Model model;
        model.variable("x");

        bool rejected = false;

        try {
            model.variable("x");
        } catch (const std::invalid_argument&) {
            rejected = true;
        }

        require(rejected, "Nom duplique accepte");
    });

    run("Rejet d'un modele vide", [&] {
        mp::Model model;

        const auto result = orchestrator.solve(model);

        require(
            result.stop == mp::StopReason::InvalidModel,
            "Le modele vide doit etre rejete"
        );
    });

    run("Rejet des options invalides", [&] {
        mp::Model model;
        model.variable("x");

        mp::SolveOptions options;
        options.time_limit_s = -1.0;

        const auto result = orchestrator.solve(
            model,
            options
        );

        require(
            result.stop == mp::StopReason::InvalidOptions,
            "La limite de temps negative doit etre rejetee"
        );
    });

    run("Rejet des symboles externes", [&] {
        mp::Model model;

        const auto x = model.variable("x");
        const auto external = casadi::MX::sym("external");

        model.minimize(x + external);

        const auto result = orchestrator.solve(model);

        require(
            result.stop == mp::StopReason::InvalidModel,
            "Un symbole non declare doit etre rejete"
        );
    });

    run("Rejet explicite des MINLP", [&] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            3.0,
            mp::VariableType::Integer
        );

        model.minimize((x - 1.0) * (x - 1.0));

        const auto result = orchestrator.solve(model);

        require(
            result.kind == mp::ProblemKind::MINLP &&
            result.stop == mp::StopReason::UnsupportedProblem,
            "Le MINLP ne doit pas etre relaxe silencieusement"
        );
    });

    run("Validation independante de l'integralite", [] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            2.0,
            mp::VariableType::Integer
        );

        model.minimize(x);

        mp::Result candidate;
        candidate.x = casadi::DM(
            std::vector<double>{0.5}
        );

        mp::validate_primal(model, candidate);

        require(
            candidate.primal.evaluated &&
            !candidate.primal.feasible,
            "Un point fractionnaire ne doit pas etre admissible"
        );

        require(
            std::abs(
                candidate.primal.max_integrality_violation - 0.5
            ) < 1e-12,
            "Violation d'integralite incorrecte"
        );
    });

    run("Validation d'un candidat apres limite de temps", [] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            2.0,
            mp::VariableType::Integer
        );

        model.minimize(x + 3.0);

        mp::Result candidate;
        candidate.stop = mp::StopReason::TimeLimit;

        candidate.x = casadi::DM(
            std::vector<double>{1.0}
        );

        mp::validate_primal(model, candidate);

        require(
            candidate.primal.feasible,
            "Le candidat devrait etre admissible"
        );

        require(
            candidate.stop == mp::StopReason::TimeLimit,
            "La validation ne doit pas changer la cause d'arret"
        );

        require(
            std::abs(
                static_cast<double>(candidate.objective) - 4.0
            ) < 1e-12,
            "Objectif mal recalcule"
        );

        require(
            candidate.optimality ==
                mp::Optimality::NotEstablished,
            "La faisabilite ne prouve pas l'optimalite"
        );
    });

    run("LP de reference", [&] {
        mp::Model model;

        const auto x = model.variable("x");
        const auto y = model.variable("y");

        model.minimize(-3.0 * x - 2.0 * y);

        model.subject_to(x + y, -mp::INF, 4.0);
        model.subject_to(2.0 * x + y, -mp::INF, 5.5);

        expect_solution(
            orchestrator.solve(model),
            mp::ProblemKind::LP,
            -9.5
        );
    });

    run("MILP de reference", [&] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            mp::INF,
            mp::VariableType::Integer
        );

        const auto y = model.variable(
            "y",
            0.0,
            mp::INF,
            mp::VariableType::Integer
        );

        model.minimize(-3.0 * x - 2.0 * y);

        model.subject_to(x + y, -mp::INF, 4.0);
        model.subject_to(2.0 * x + y, -mp::INF, 5.5);

        expect_solution(
            orchestrator.solve(model),
            mp::ProblemKind::MILP,
            -9.0
        );
    });

    run("Maximisation avec constante", [&] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            4.0
        );

        model.maximize(3.0 * x + 7.0);

        expect_solution(
            orchestrator.solve(model),
            mp::ProblemKind::LP,
            19.0
        );
    });

    run("Variable binaire", [&] {
        mp::Model model;

        const auto b = model.binary("b");

        model.maximize(5.0 * b + 2.0);

        // Une variable binaire <= 0.75 vaut nécessairement 0.
        model.subject_to(b, -mp::INF, 0.75);

        expect_solution(
            orchestrator.solve(model),
            mp::ProblemKind::MILP,
            2.0
        );
    });

    run("NLP de reference", [&] {
        mp::Model model;

        const auto z = model.variable(
            "z",
            0.0,
            3.0,
            mp::VariableType::Continuous,
            0.5
        );

        model.minimize((z - 2.0) * (z - 2.0));
        model.subject_to(z * z, -mp::INF, 2.0);

        const auto result = orchestrator.solve(model);

        expect_solution(
            result,
            mp::ProblemKind::NLP,
            6.0 - 4.0 * std::sqrt(2.0)
        );

        require(
            result.optimality != mp::Optimality::GlobalReported,
            "Ipopt ne doit pas annoncer une garantie globale"
        );
    });

    run("LP infaisable", [&] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            1.0
        );

        model.minimize(x);
        model.subject_to(x, 2.0, mp::INF);

        const auto result = orchestrator.solve(model);

        if (result.stop != mp::StopReason::Infeasible &&
            result.stop !=
                mp::StopReason::InfeasibleOrUnbounded) {
            std::ostringstream diagnostic;
            mp::print_result(diagnostic, result);

            throw std::runtime_error(diagnostic.str());
        }

        require(
            !result.primal.feasible,
            "Le modele infaisable ne doit pas avoir "
            "de candidat admissible"
        );
    });

    run("MILP infaisable par integralite", [&] {
        mp::Model model;

        const auto x = model.variable(
            "x",
            0.0,
            1.0,
            mp::VariableType::Integer
        );

        model.minimize(x);
        model.subject_to(x, 0.5, 0.5);

        const auto result = orchestrator.solve(model);

        require(
            result.stop == mp::StopReason::Infeasible ||
            result.stop ==
                mp::StopReason::InfeasibleOrUnbounded,
            "Le MILP devrait etre declare infaisable"
        );

        require(
            !result.primal.feasible,
            "Aucun entier ne satisfait x=0.5"
        );
    });

    run("LP non borne", [&] {
        mp::Model model;

        const auto x = model.variable("x");

        model.minimize(-x);

        const auto result = orchestrator.solve(model);

        if (result.stop != mp::StopReason::Unbounded &&
            result.stop !=
                mp::StopReason::InfeasibleOrUnbounded) {
            std::ostringstream diagnostic;
            mp::print_result(diagnostic, result);

            throw std::runtime_error(diagnostic.str());
        }

        require(
            result.optimality ==
                mp::Optimality::NotEstablished,
            "Un probleme non borne n'a pas d'optimum fini"
        );
    });

    std::cout
        << "\nTests reussis: " << passed
        << "\nTests echoues: " << failed
        << '\n';

    return failed == 0 ? 0 : 1;
}
