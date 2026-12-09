#include "solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <iomanip>
#include <initializer_list>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mp {

using casadi::DM;
using casadi::Function;
using casadi::MX;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_seconds(Clock::time_point start) {
    return std::chrono::duration<double>(
        Clock::now() - start
    ).count();
}

void check_bounds(double lower, double upper) {
    if (std::isnan(lower) ||
        std::isnan(upper) ||
        lower > upper ||
        lower == INF ||
        upper == -INF) {
        throw std::invalid_argument("Bornes invalides");
    }
}

void check_scalar(const MX& expression) {
    if (expression.numel() != 1) {
        throw std::invalid_argument(
            "Une expression scalaire est requise"
        );
    }
}

bool valid_tolerances(const FeasibilityTolerances& tolerance) {
    return
        std::isfinite(tolerance.absolute) &&
        std::isfinite(tolerance.relative) &&
        std::isfinite(tolerance.integrality) &&
        tolerance.absolute >= 0.0 &&
        tolerance.relative >= 0.0 &&
        tolerance.relative < 1.0 &&
        tolerance.integrality >= 0.0 &&
        tolerance.integrality < 0.5 &&
        (tolerance.absolute > 0.0 || tolerance.relative > 0.0);
}

std::string options_error(const SolveOptions& options) {
    if (!std::isfinite(options.time_limit_s) ||
        options.time_limit_s <= 0.0) {
        return "La limite de temps doit etre finie et positive";
    }

    if (!std::isfinite(options.mip_rel_gap) ||
        options.mip_rel_gap < 0.0) {
        return "Le gap MILP doit etre fini et positif ou nul";
    }

    if (!std::isfinite(options.nlp_tolerance) ||
        options.nlp_tolerance <= 0.0) {
        return "La tolerance NLP doit etre finie et positive";
    }

    if (options.nlp_max_iterations <= 0) {
        return "Le nombre maximal d'iterations doit etre positif";
    }

    if (!valid_tolerances(options.feasibility)) {
        return "Tolerances de validation invalides";
    }

    return {};
}

MX make_x(const Model& model) {
    std::vector<MX> symbols;
    symbols.reserve(model.variables().size());

    for (const auto& variable : model.variables()) {
        symbols.push_back(variable.symbol);
    }

    return MX::vertcat(symbols);
}

MX make_g(const Model& model) {
    if (model.constraints().empty()) {
        return MX::zeros(0, 1);
    }

    std::vector<MX> expressions;
    expressions.reserve(model.constraints().size());

    for (const auto& constraint : model.constraints()) {
        expressions.push_back(constraint.expression);
    }

    return MX::vertcat(expressions);
}

bool finite_matrix(const DM& values) {
    for (casadi_int i = 0; i < values.numel(); ++i) {
        if (!std::isfinite(static_cast<double>(values(i)))) {
            return false;
        }
    }

    return true;
}

std::string normalized_key(std::string_view text) {
    std::string key;
    key.reserve(text.size());

    for (unsigned char character : text) {
        if (std::isalnum(character)) {
            key.push_back(
                static_cast<char>(std::tolower(character))
            );
        }
    }

    return key;
}

bool one_of(
    const std::string& value,
    std::initializer_list<std::string_view> candidates
) {
    for (const auto candidate : candidates) {
        if (value == candidate) {
            return true;
        }
    }

    return false;
}

bool is_nonlinear(ProblemKind kind) {
    return kind == ProblemKind::NLP ||
           kind == ProblemKind::MINLP;
}

std::string canonical_status(
    const std::string& status,
    ProblemKind kind
) {
    std::string key = normalized_key(status);

    if (kind != ProblemKind::LP &&
        kind != ProblemKind::MILP) {
        return key;
    }

    // Variantes textuelles des statuts HiGHS.
    for (const std::string_view prefix : {
        "khighsmodelstatus",
        "highsmodelstatusk",
        "highsmodelstatus"
    }) {
        if (key.starts_with(prefix)) {
            key.erase(0, prefix.size());
            break;
        }
    }

    if (key.size() > 1 && key.front() == 'k') {
        key.erase(0, 1);
    }

    // Certains adaptateurs peuvent exposer l'enum numérique.
    static constexpr std::pair<
        std::string_view,
        std::string_view
    > codes[] = {
        {"0",  "notset"},
        {"1",  "loaderror"},
        {"2",  "modelerror"},
        {"3",  "presolveerror"},
        {"4",  "solveerror"},
        {"5",  "postsolveerror"},
        {"6",  "modelempty"},
        {"7",  "optimal"},
        {"8",  "infeasible"},
        {"9",  "unboundedorinfeasible"},
        {"10", "unbounded"},
        {"11", "objectivebound"},
        {"12", "objectivetarget"},
        {"13", "timelimit"},
        {"14", "iterationlimit"},
        {"15", "unknown"},
        {"16", "solutionlimit"},
        {"17", "interrupt"},
        {"18", "memorylimit"}
    };

    for (const auto& [code, label] : codes) {
        if (key == code) {
            return std::string(label);
        }
    }

    return key;
}

std::string text_stat(
    const casadi::Dict& stats,
    const std::string& key
) {
    const auto iterator = stats.find(key);

    if (iterator == stats.end()) {
        return {};
    }

    try {
        if (iterator->second.is_string()) {
            return iterator->second.to_string();
        }

        std::ostringstream output;
        output << iterator->second;
        return output.str();
    } catch (const std::exception&) {
        return {};
    }
}

bool bool_stat(
    const casadi::Dict& stats,
    const std::string& key
) {
    const auto iterator = stats.find(key);

    if (iterator == stats.end()) {
        return false;
    }

    try {
        return iterator->second.to_bool();
    } catch (const std::exception&) {
        return false;
    }
}

std::optional<double> numeric_stat(
    const casadi::Dict& stats,
    const std::string& key
) {
    const auto iterator = stats.find(key);

    if (iterator == stats.end()) {
        return std::nullopt;
    }

    try {
        const double value = iterator->second.to_double();

        if (std::isfinite(value)) {
            return value;
        }
    } catch (const std::exception&) {
        // Statistique absente ou non numérique : non disponible.
    }

    return std::nullopt;
}

void append_message(
    std::string& destination,
    const std::string& message
) {
    if (!destination.empty()) {
        destination += " | ";
    }

    destination += message;
}

} // namespace

MX Model::variable(
    const std::string& name,
    double lower,
    double upper,
    VariableType type,
    double initial
) {
    if (name.empty()) {
        throw std::invalid_argument("Nom de variable vide");
    }

    const bool duplicate = std::any_of(
        variables_.begin(),
        variables_.end(),
        [&](const Variable& variable) {
            return variable.name == name;
        }
    );

    if (duplicate) {
        throw std::invalid_argument(
            "Nom de variable deja utilise: " + name
        );
    }

    if (type != VariableType::Continuous &&
        type != VariableType::Integer &&
        type != VariableType::Binary) {
        throw std::invalid_argument("Type de variable invalide");
    }

    check_bounds(lower, upper);

    if (type == VariableType::Binary) {
        lower = std::max(lower, 0.0);
        upper = std::min(upper, 1.0);

        check_bounds(lower, upper);
    }

    if (!std::isfinite(initial)) {
        throw std::invalid_argument(
            "Le point initial doit etre fini"
        );
    }

    MX symbol = MX::sym(name);

    variables_.push_back(Variable{
        name,
        symbol,
        lower,
        upper,
        std::clamp(initial, lower, upper),
        type
    });

    return symbol;
}

void Model::minimize(const MX& expression) {
    check_scalar(expression);

    objective_ = expression;
    sense_ = ObjectiveSense::Minimize;
}

void Model::maximize(const MX& expression) {
    check_scalar(expression);

    objective_ = expression;
    sense_ = ObjectiveSense::Maximize;
}

void Model::subject_to(
    const MX& expression,
    double lower,
    double upper
) {
    check_scalar(expression);
    check_bounds(lower, upper);

    constraints_.push_back(Constraint{
        expression,
        lower,
        upper
    });
}

const char* to_string(ProblemKind kind) {
    switch (kind) {
        case ProblemKind::LP:    return "LP";
        case ProblemKind::MILP:  return "MILP";
        case ProblemKind::NLP:   return "NLP";
        case ProblemKind::MINLP: return "MINLP";
        default:                 return "inconnu";
    }
}

const char* to_string(StopReason reason) {
    switch (reason) {
        case StopReason::Converged:
            return "convergence";
        case StopReason::TimeLimit:
            return "limite_temps";
        case StopReason::IterationLimit:
            return "limite_iterations";
        case StopReason::OtherLimit:
            return "autre_limite";
        case StopReason::Infeasible:
            return "infaisable";
        case StopReason::LocalInfeasibility:
            return "infeasibilite_locale_detectee";
        case StopReason::Unbounded:
            return "non_borne";
        case StopReason::InfeasibleOrUnbounded:
            return "infaisable_ou_non_borne";
        case StopReason::Interrupted:
            return "interrompu";
        case StopReason::NumericalFailure:
            return "difficulte_numerique";
        case StopReason::InvalidModel:
            return "modele_invalide";
        case StopReason::InvalidOptions:
            return "options_invalides";
        case StopReason::UnsupportedProblem:
            return "probleme_non_pris_en_charge";
        case StopReason::BackendUnavailable:
            return "moteur_indisponible";
        case StopReason::BackendError:
            return "erreur_moteur";
        default:
            return "inconnu";
    }
}

const char* to_string(Optimality optimality) {
    switch (optimality) {
        case Optimality::GlobalReported:
            return "globale_rapportee_aux_tolerances_du_moteur";
        case Optimality::LocalConvergenceReported:
            return "convergence_locale_rapportee";
        default:
            return "non_etablie";
    }
}

StopReason normalize_stop(
    const std::string& native_status,
    ProblemKind kind,
    bool native_success,
    const std::string& unified_status
) {
    const std::string key = canonical_status(
        native_status,
        kind
    );

    const bool nonlinear = is_nonlinear(kind);

    if (one_of(key, {
        "timelimit",
        "timelimitreached",
        "maximumcputimeexceeded",
        "maximumwalltimeexceeded"
    })) {
        return StopReason::TimeLimit;
    }

    if (one_of(key, {
        "iterationlimit",
        "iterationlimitreached",
        "maximumiterationsexceeded"
    })) {
        return StopReason::IterationLimit;
    }

    if (one_of(key, {
        "infeasibleorunbounded",
        "unboundedorinfeasible",
        "primalinfeasibleorunbounded"
    })) {
        return nonlinear
            ? StopReason::Unknown
            : StopReason::InfeasibleOrUnbounded;
    }

    if (one_of(key, {
        "infeasible",
        "infeasibleproblemdetected"
    })) {
        return nonlinear
            ? StopReason::LocalInfeasibility
            : StopReason::Infeasible;
    }

    if (key == "unbounded") {
        // Ne pas convertir une divergence NLP en preuve.
        return nonlinear
            ? StopReason::Unknown
            : StopReason::Unbounded;
    }

    if (one_of(key, {
        "interrupt",
        "interrupted",
        "userrequestedstop",
        "interruptedbyuser",
        "interruptedbyhighs",
        "highsinterrupt"
    })) {
        return StopReason::Interrupted;
    }

    if (one_of(key, {
        "objectivebound",
        "objectivetarget",
        "boundonobjectivereached",
        "targetforobjectivereached",
        "solutionlimit",
        "solutionlimitreached",
        "memorylimit",
        "memorylimitreached"
    })) {
        return StopReason::OtherLimit;
    }

    if (one_of(key, {
        "invalidnumberdetected",
        "errorinstepcomputation",
        "divergingiterates",
        "restorationfailed",
        "searchdirectionbecomestoosmall"
    })) {
        return StopReason::NumericalFailure;
    }

    if (one_of(key, {
        "invalidproblemdefinition",
        "notenoughdegreesoffreedom"
    })) {
        return StopReason::InvalidModel;
    }

    if (key == "invalidoption") {
        return StopReason::InvalidOptions;
    }

    if (one_of(key, {
        "loaderror",
        "modelerror",
        "presolveerror",
        "solveerror",
        "postsolveerror",
        "internalerror",
        "insufficientmemory",
        "unrecoverableexception",
        "nonipoptexceptionthrown",
        "exception"
    })) {
        return StopReason::BackendError;
    }

    if (one_of(key, {
        "optimal",
        "modelempty",
        "solvesucceeded",
        "solvedtoacceptablelevel",
        "feasiblepointfound"
    })) {
        return StopReason::Converged;
    }

    const std::string unified = normalized_key(unified_status);

    if (unified == "solverretsuccess") {
        return StopReason::Converged;
    }

    if (unified == "solverretlimited") {
        return StopReason::OtherLimit;
    }

    if (unified == "solverretnan") {
        return StopReason::NumericalFailure;
    }

    if (unified == "solverretinfeasible") {
        return nonlinear
            ? StopReason::LocalInfeasibility
            : StopReason::Infeasible;
    }

    if (native_success) {
        return StopReason::Converged;
    }

    return StopReason::Unknown;
}

void validate_primal(
    const Model& model,
    Result& result,
    const FeasibilityTolerances& tolerance
) {
    result.primal = PrimalCheck{};

    result.objective = DM(
        std::numeric_limits<double>::quiet_NaN()
    );

    auto& report = result.primal;

    if (!valid_tolerances(tolerance)) {
        report.message = "tolerances_invalides";
        return;
    }

    const auto n = static_cast<casadi_int>(
        model.variables().size()
    );

    if (n == 0) {
        report.message = "modele_sans_variables";
        return;
    }

    if (result.x.size1() != n ||
        result.x.size2() != 1 ||
        !finite_matrix(result.x)) {
        report.message =
            "point_absent_dimensions_invalides_ou_non_fini";
        return;
    }

    report.point_available = true;

    try {
        const MX x = make_x(model);
        const MX g = make_g(model);

        Function evaluate(
            "mp_validate",
            std::vector<MX>{x},
            std::vector<MX>{model.objective(), g}
        );

        const auto values = evaluate(
            std::vector<DM>{result.x}
        );

        if (!finite_matrix(values.at(0)) ||
            !finite_matrix(values.at(1))) {
            throw std::runtime_error(
                "objectif_ou_contraintes_non_finis"
            );
        }

        report.evaluated = true;
        report.feasible = true;

        report.max_bound_violation = 0.0;
        report.max_constraint_violation = 0.0;
        report.max_integrality_violation = 0.0;

        result.objective = values.at(0);

        auto check_side = [&](
            double value,
            double bound,
            bool lower,
            double& maximum
        ) {
            if (!std::isfinite(bound)) {
                return true;
            }

            const double violation = std::max(
                0.0,
                lower ? bound - value : value - bound
            );

            maximum = std::max(maximum, violation);

            const double allowed =
                tolerance.absolute +
                tolerance.relative *
                std::max(std::abs(value), std::abs(bound));

            return std::isfinite(violation) &&
                   violation <= allowed;
        };

        for (casadi_int j = 0; j < n; ++j) {
            const auto index = static_cast<std::size_t>(j);
            const auto& variable = model.variables()[index];

            const double value =
                static_cast<double>(result.x(j));

            const bool lower_ok = check_side(
                value,
                variable.lower,
                true,
                report.max_bound_violation
            );

            const bool upper_ok = check_side(
                value,
                variable.upper,
                false,
                report.max_bound_violation
            );

            report.feasible =
                report.feasible && lower_ok && upper_ok;

            if (variable.type != VariableType::Continuous) {
                const double violation =
                    std::abs(value - std::round(value));

                report.max_integrality_violation = std::max(
                    report.max_integrality_violation,
                    violation
                );

                report.feasible =
                    report.feasible &&
                    violation <= tolerance.integrality;
            }
        }

        for (std::size_t i = 0;
             i < model.constraints().size();
             ++i) {
            const auto& constraint = model.constraints()[i];

            const double activity = static_cast<double>(
                values.at(1)(static_cast<casadi_int>(i))
            );

            const bool lower_ok = check_side(
                activity,
                constraint.lower,
                true,
                report.max_constraint_violation
            );

            const bool upper_ok = check_side(
                activity,
                constraint.upper,
                false,
                report.max_constraint_violation
            );

            report.feasible =
                report.feasible && lower_ok && upper_ok;
        }

        report.message = report.feasible
            ? "admissible_aux_tolerances"
            : "candidat_non_admissible";

    } catch (const std::exception& error) {
        report.feasible = false;
        report.evaluated = false;

        report.message =
            std::string("evaluation_impossible: ") +
            error.what();

        result.objective = DM(
            std::numeric_limits<double>::quiet_NaN()
        );
    }
}

Result Orchestrator::solve(
    const Model& model,
    const SolveOptions& options
) const {
    const auto started = Clock::now();

    Result result;

    auto finish = [&]() {
        result.elapsed_time_s = elapsed_seconds(started);
        return result;
    };

    const std::string configuration_error =
        options_error(options);

    if (!configuration_error.empty()) {
        result.stop = StopReason::InvalidOptions;
        result.message = configuration_error;
        return finish();
    }

    if (model.variables().empty()) {
        result.stop = StopReason::InvalidModel;
        result.message = "Au moins une variable est requise";
        return finish();
    }

    MX x;
    MX g;

    bool nonlinear = false;

    const bool integer = std::any_of(
        model.variables().begin(),
        model.variables().end(),
        [](const Variable& variable) {
            return variable.type != VariableType::Continuous;
        }
    );

    try {
        x = make_x(model);
        g = make_g(model);

        // Vérifie notamment l'absence de symboles externes.
        Function model_check(
            "mp_model_check",
            std::vector<MX>{x},
            std::vector<MX>{model.objective(), g}
        );

        (void)model_check;

        nonlinear =
            !MX::is_linear(model.objective(), x) ||
            !MX::is_linear(g, x);

    } catch (const std::exception& error) {
        result.stop = StopReason::InvalidModel;
        result.message = error.what();
        return finish();
    }

    if (nonlinear && integer) {
        result.kind = ProblemKind::MINLP;
        result.stop = StopReason::UnsupportedProblem;

        result.message =
            "MINLP non pris en charge; aucune relaxation "
            "automatique des variables entieres";

        return finish();
    }

    result.kind = nonlinear
        ? ProblemKind::NLP
        : (integer ? ProblemKind::MILP : ProblemKind::LP);

    result.backend = nonlinear
        ? "Ipopt/MUMPS"
        : "HiGHS";

    bool available = false;

    try {
        available = nonlinear
            ? casadi::has_nlpsol("ipopt")
            : casadi::has_conic("highs");

    } catch (const std::exception& error) {
        result.stop = StopReason::BackendUnavailable;
        result.message = error.what();
        return finish();
    }

    if (!available) {
        result.stop = StopReason::BackendUnavailable;

        result.message = nonlinear
            ? "Plugin CasADi ipopt absent"
            : "Plugin CasADi highs absent";

        return finish();
    }

    std::vector<double> lower;
    std::vector<double> upper;
    std::vector<double> initial;
    std::vector<bool> discrete;

    for (const auto& variable : model.variables()) {
        lower.push_back(variable.lower);
        upper.push_back(variable.upper);
        initial.push_back(variable.initial);

        discrete.push_back(
            variable.type != VariableType::Continuous
        );
    }

    std::vector<double> constraint_lower;
    std::vector<double> constraint_upper;

    for (const auto& constraint : model.constraints()) {
        constraint_lower.push_back(constraint.lower);
        constraint_upper.push_back(constraint.upper);
    }

    // Tous les moteurs reçoivent une minimisation.
    const MX engine_objective =
        model.sense() == ObjectiveSense::Minimize
        ? model.objective()
        : -model.objective();

    const casadi::MXDict problem{
        {"x", x},
        {"f", engine_objective},
        {"g", g}
    };

    casadi::Dict engine_options{
        {"error_on_fail", false},
        {"print_time", options.verbose}
    };

    if (nonlinear) {
        engine_options["ipopt"] = casadi::Dict{
            {"print_level", options.verbose ? 5 : 0},
            {"sb", "yes"},
            {"linear_solver", "mumps"},
            {"tol", options.nlp_tolerance},
            {"max_iter", options.nlp_max_iterations},
            {"max_cpu_time", options.time_limit_s}
        };
    } else {
        engine_options["discrete"] = discrete;

        casadi::Dict highs_options{
            {"output_flag", options.verbose},
            {"time_limit", options.time_limit_s}
        };

        if (integer) {
            highs_options["mip_rel_gap"] =
                options.mip_rel_gap;
        }

        engine_options["highs"] = highs_options;
    }

    Function engine;

    try {
        engine = nonlinear
            ? casadi::nlpsol(
                "mp_engine",
                "ipopt",
                problem,
                engine_options
            )
            : casadi::qpsol(
                "mp_engine",
                "highs",
                problem,
                engine_options
            );

    } catch (const std::exception& error) {
        result.stop = StopReason::BackendError;

        result.message =
            std::string("Initialisation du moteur: ") +
            error.what();

        return finish();
    }

    const casadi::DMDict inputs{
        {"lbx", DM(lower)},
        {"ubx", DM(upper)},
        {"x0", DM(initial)},
        {"lbg", DM(constraint_lower)},
        {"ubg", DM(constraint_upper)}
    };

    casadi::DMDict values;

    const auto engine_started = Clock::now();

    try {
        values = engine(inputs);

    } catch (const std::exception& error) {
        result.engine_wall_time_s =
            elapsed_seconds(engine_started);

        result.stop = StopReason::BackendError;

        result.message =
            std::string("Resolution: ") +
            error.what();

        return finish();
    }

    result.engine_wall_time_s =
        elapsed_seconds(engine_started);

    try {
        result.native_stats = engine.stats();

    } catch (const std::exception& error) {
        append_message(
            result.message,
            std::string("Statistiques indisponibles: ") +
            error.what()
        );
    }

    result.native_status = text_stat(
        result.native_stats,
        "return_status"
    );

    result.unified_status = text_stat(
        result.native_stats,
        "unified_return_status"
    );

    result.native_success = bool_stat(
        result.native_stats,
        "success"
    );

    result.stop = normalize_stop(
        result.native_status,
        result.kind,
        result.native_success,
        result.unified_status
    );

    if (result.kind == ProblemKind::MILP) {
        const auto gap = numeric_stat(
            result.native_stats,
            "mip_gap"
        );

        if (gap && *gap >= 0.0) {
            result.native_mip_gap = gap;
        }
    }

    const auto point = values.find("x");

    if (point != values.end()) {
        result.x = point->second;
    }

    // Validation également après une limite de temps,
    // si un point est effectivement retourné.
    validate_primal(
        model,
        result,
        options.feasibility
    );

    if (result.stop == StopReason::Converged &&
        result.native_success &&
        result.primal.feasible) {
        const std::string key = canonical_status(
            result.native_status,
            result.kind
        );

        if (!nonlinear && key == "optimal") {
            result.optimality = Optimality::GlobalReported;

        } else if (nonlinear && one_of(key, {
            "solvesucceeded",
            "solvedtoacceptablelevel"
        })) {
            result.optimality =
                Optimality::LocalConvergenceReported;
        }
    }

    if (result.native_success && !result.primal.feasible) {
        append_message(
            result.message,
            "Le point retourne ne passe pas "
            "la validation primale"
        );
    }

    return finish();
}

void print_result(
    std::ostream& output,
    const Result& result
) {
    output << std::setprecision(12);

    output
        << to_string(result.kind)
        << " / "
        << (result.backend.empty()
            ? "aucun moteur"
            : result.backend)
        << "\nArret: "
        << to_string(result.stop)
        << "\nStatut natif: "
        << (result.native_status.empty()
            ? "indisponible"
            : result.native_status)
        << "\nSucces natif: "
        << (result.native_success ? "oui" : "non")
        << "\nValidation: "
        << result.primal.message
        << "\nOptimalite: "
        << to_string(result.optimality)
        << "\nTemps total: "
        << result.elapsed_time_s
        << " s\n";

    if (result.engine_wall_time_s) {
        output
            << "Temps appel moteur: "
            << *result.engine_wall_time_s
            << " s\n";
    }

    if (result.kind == ProblemKind::MILP) {
        output << "Gap MILP natif: ";

        if (result.native_mip_gap) {
            output << *result.native_mip_gap << '\n';
        } else {
            output << "non expose par le plugin\n";
        }
    }

    if (result.primal.evaluated) {
        output
            << "Violation bornes: "
            << result.primal.max_bound_violation
            << "\nViolation contraintes: "
            << result.primal.max_constraint_violation
            << "\nViolation integralite: "
            << result.primal.max_integrality_violation
            << '\n';
    }

    if (result.primal.feasible) {
        output
            << "Candidat x = " << result.x
            << "\nObjectif original = "
            << result.objective
            << '\n';
    }

    if (!result.message.empty()) {
        output << "Diagnostic: " << result.message << '\n';
    }

    output << '\n';
}

} // namespace mp
