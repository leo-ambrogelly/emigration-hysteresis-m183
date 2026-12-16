using Pkg

Pkg.activate(@__DIR__)
Pkg.instantiate()

const MASTER_START = time()

@info "Generating the Greek emigration figure"
module EmigrationSeriesStage
include(joinpath(@__DIR__, "analysis", "emigration_series.jl"))
end
EmigrationSeriesStage.main()

@info "Running basin-switching experiments and revised-model visuals"
module RevisedVisualStage
include(joinpath(@__DIR__, "analysis", "revised_bifurcation_visuals.jl"))
end

@info "Continuing equilibria and generating bifurcation diagrams"
module BifurcationStage
include(joinpath(@__DIR__, "analysis", "revised_bifurcation_diagrams.jl"))
end

@info "Calibrating the Greece scenarios and holdout exercise"
module GreeceFitStage
include(joinpath(@__DIR__, "estimation", "fit_revised_greece.jl"))
end
GreeceFitStage.main()

@info "Generating Greece fitted outcomes and phase planes"
module GreeceVisualStage
include(joinpath(@__DIR__, "analysis", "greece_revised_fitted_visuals.jl"))
end
GreeceVisualStage.main()

@info "Checking regenerated results against the paper"
module VerificationStage
include(joinpath(@__DIR__, "analysis", "verify_paper_outputs.jl"))
end
VerificationStage.main()

@info "Standalone reproduction completed" elapsed_seconds = round(time() - MASTER_START; digits = 1)
