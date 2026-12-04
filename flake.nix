{
  description = "system-one-llm: making a decision model (jevos) write answers";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (ps: [ ps.nltk ]))  # nltk reads the WordNet files below
            pkgs.wordnet                                   # Princeton WordNet 3.0: dictionary + `wn` CLI
          ];
          # the WordNet dictionary files (index.noun, data.noun, cntlist.rev, ...) for nltk
          WORDNET_DICT = "${pkgs.wordnet}/dict";
        };
      });
    };
}
