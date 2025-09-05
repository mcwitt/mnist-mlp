{
  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-darwin"
      ];
      forAllSystems' = nixpkgs.lib.genAttrs systems;
      mkPkgs = system: nixpkgs.legacyPackages.${system};
      forAllSystems = f: forAllSystems' (system: f (mkPkgs system) system);
    in
    {
      devShells = forAllSystems (
        pkgs: system: {
          default = pkgs.mkShell {
            packages =
              let
                python = pkgs.python3.withPackages (
                  ps: with ps; [
                    matplotlib
                    numpy
                    scikit-learn
                    torch
                    torchvision

                    jupytext
                    jupyterlab
                  ]
                );
              in
              [ python ];
          };
        }
      );
    };
}
