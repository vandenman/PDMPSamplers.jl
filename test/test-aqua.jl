@isdefined(PDMPSamplers) || include(joinpath(@__DIR__, "testsetup.jl"))

using Aqua

@testset "Aqua.jl" begin
  Aqua.test_all(
    PDMPSamplers;
    # ambiguities=(exclude=[SomePackage.some_function], broken=true),
    stale_deps=(ignore=[:JSON],), # JSON is loaded only by the BridgeStan extension.
    # deps_compat=(ignore=[:SomeOtherPackage],),
    # piracies=false,
  )
end