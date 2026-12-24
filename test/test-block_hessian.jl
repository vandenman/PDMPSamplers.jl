module TestBlockHessian
using Test, LinearAlgebra, Random, SparseArrays, PDMPSamplers
const P = PDMPSamplers
@testset "Symmetric block probes" begin
    rng = Xoshiro(47)
    D = blockdiag(spdiagm([1.]), [sparse([2.0 .2; .2 3.]) for _ in 1:10]...)
    B = randn(rng,21,3)
    p = randperm(rng,24)
    H = sparse([D B; B' Matrix(1.0I,3,3)])[p,p]
    plan = P._BlockProbes(triu(H),24)
    calls = Ref(0)
    hvp!(out,x,v) = (calls[]+=1; mul!(out,H,v))
    @test P._block_hessian(hvp!,plan,zeros(24)) == H
    @test calls[] == 3+2+1
    @test_throws DimensionMismatch P._BlockProbes(H,25)
    @test_throws ArgumentError P._block_hessian(hvp!,P._BlockProbes(spdiagm(ones(24)),24),zeros(24))
    # A structural zero may become nonzero elsewhere. Preserve its slot.
    diagonal = spdiagm(ones(24))
    Z = P._block_hessian((y,x,v)->copyto!(y,v),plan,zeros(24))
    @test Z == diagonal
    @test nnz(Z) == nnz(H)
    # Verify a large diagonal model stays linear in storage and probe count.
    n = 10_000
    diagplan = P._BlockProbes(spdiagm(trues(n)),n)
    calls[] = 0
    result = P._block_hessian(diagplan,zeros(n)) do y,x,v
        calls[] += 1
        copyto!(y,v)
    end
    @test calls[] == 2
    @test nnz(result) == n
end
end
