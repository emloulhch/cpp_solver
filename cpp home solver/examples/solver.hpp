#pragma once

#include <casadi/casadi.hpp>

#include <iosfwd>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace mp {

inline constexpr double INF =
    std::numeric_limits<double>::infinity();

enum class VariableType {
    Continuous,
    Integer,
    Binary
};

enum class ObjectiveSense {
    Minimize,
    Maximize
};

enum class ProblemKind {
    Unknown,
    LP,
    MILP,
    NLP,
    MINLP
};

enum class StopReason {
    Unknown,
    Converged,
    TimeLimit,
    IterationLimit,
    OtherLimit,
    Infeasible,
    LocalInfeasibility,
    Unbounded,
    InfeasibleOrUnbounded,
    Interrupted,
    NumericalFailure,
    InvalidModel,
    InvalidOptions,
    UnsupportedProblem,
    BackendUnavailable,
    BackendError
};

// Indication rapportée par le moteur.
// La validation primale ne vérifie pas l'optimalité.
enum class Optimality {
    NotEstablished,
    GlobalReported,
    LocalConvergenceReported
};

struct Variable {
    std::string name;
    casadi::MX symbol;

    double lower;
    double upper;
    double initial;

    VariableType type;
};

struct Constraint {
    casadi::MX expression;

    double lower;
    double upper;
};

class Model {
public:
    casadi::MX variable(
        const std::string& name,
        double lower = 0.0,
        double upper = INF,
        VariableType type = VariableType::Continuous,
        double initial = 0.0
    );

    casadi::MX binary(
        const std::string& name,
        double initial = 0.0
    ) {
        return variable(
            name,
            0.0,
            1.0,
            VariableType::Binary,
            initial
        );
    }

    void minimize(const casadi::MX& expression);

    void maximize(const casadi::MX& expression);

    // lower <= expression <= upper
    void subject_to(
        const casadi::MX& expression,
        double lower,
        double upper
    );

    const std::vector<Variable>& variables() const noexcept {
        return variables_;
    }

    const std::vector<Constraint>& constraints() const noexcept {
        return constraints_;
    }

    const casadi::MX& objective() const noexcept {
        return objective_;
    }

    ObjectiveSense sense() const noexcept {
        return sense_;
    }

private:
    std::vector<Variable> variables_;
    std::vector<Constraint> constraints_;

    casadi::MX objective_ = casadi::MX(0.0);
    ObjectiveSense sense_ = ObjectiveSense::Minimize;
};

struct FeasibilityTolerances {
    double absolute = 1e-6;
    double relative = 1e-9;
    double integrality = 1e-6;
};

struct SolveOptions {
    // HiGHS : temps écoulé.
    // Ipopt : temps CPU.
    // Cette limite ne couvre pas toute la préparation du modèle.
    double time_limit_s = 60.0;

    double mip_rel_gap = 1e-4;

    double nlp_tolerance = 1e-8;
    int nlp_max_iterations = 3000;

    bool verbose = false;

    FeasibilityTolerances feasibility;
};

struct PrimalCheck {
    // Un vecteur fini de bonnes dimensions est disponible.
    bool point_available = false;

    // L'objectif et les contraintes ont pu être évalués.
    bool evaluated = false;

    bool feasible = false;

    double max_bound_violation = INF;
    double max_constraint_violation = INF;
    double max_integrality_violation = INF;

    std::string message = "non_verifie";
};

struct Result {
    ProblemKind kind = ProblemKind::Unknown;
    StopReason stop = StopReason::Unknown;
    Optimality optimality = Optimality::NotEstablished;

    std::string backend;
    std::string native_status;
    std::string unified_status;
    std::string message;

    // Indicateur natif, distinct de la validation primale.
    bool native_success = false;

    casadi::DM x;

    // Objectif original, recalculé indépendamment du moteur.
    casadi::DM objective = casadi::DM(
        std::numeric_limits<double>::quiet_NaN()
    );

    PrimalCheck primal;

    // Temps total de l'orchestrateur, validation comprise.
    double elapsed_time_s = 0.0;

    // Temps écoulé autour de l'appel numérique au moteur.
    std::optional<double> engine_wall_time_s;

    // Présent seulement si le plugin expose cette statistique.
    // Il s'agit du gap natif, non recalculé.
    std::optional<double> native_mip_gap;

    // Statistiques originales conservées pour diagnostic.
    casadi::Dict native_stats;
};

const char* to_string(ProblemKind kind);

const char* to_string(StopReason reason);

const char* to_string(Optimality optimality);

StopReason normalize_stop(
    const std::string& native_status,
    ProblemKind kind,
    bool native_success,
    const std::string& unified_status = {}
);

// Vérifie le point result.x et recalcule result.objective.
// Ne modifie pas la cause d'arrêt ni le statut natif.
void validate_primal(
    const Model& model,
    Result& result,
    const FeasibilityTolerances& tolerances = {}
);

class Orchestrator {
public:
    Result solve(
        const Model& model,
        const SolveOptions& options = {}
    ) const;
};

void print_result(
    std::ostream& output,
    const Result& result
);

} // namespace mp
