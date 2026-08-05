{
  description = "Environnement de développement Rust";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      forAllSystems =
        function:
        nixpkgs.lib.genAttrs supportedSystems (
          system:
          function {
            pkgs = import nixpkgs {
              inherit system;
            };
          }
        );
    in
    {
      devShells = forAllSystems (
        { pkgs }:
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              cargo
              rustc
              rustfmt
              clippy
            ];

            shellHook = ''
              echo "Environnement Rust"
              echo "  Exécuter : cargo run"
              echo "  Formater : cargo fmt"
              echo "  Vérifier : cargo check"
              echo "  Clippy   : cargo clippy"
            '';
          };
        }
      );

      formatter = forAllSystems (
        { pkgs }:
        pkgs.nixfmt-rfc-style
      );
    };
}
