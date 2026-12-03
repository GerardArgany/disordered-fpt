using Pkg

if Base.find_package("PackageCompiler") === nothing
    Pkg.activate(mktempdir())
    Pkg.add("PackageCompiler")
end

@eval using PackageCompiler

PackageCompiler.create_app(
    @__DIR__,
    joinpath(@__DIR__, "build");
    executables=["fpt_workbench" => "julia_main"],
    precompile_execution_file=joinpath(@__DIR__, "precompile_app.jl"),
    force=true,
    include_transitive_dependencies=false,
)
