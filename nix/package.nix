{
  lib,
  rustPlatform,
  pkg-config,
  sqlite,
}:
# the check phase runs the tests that work offline; the ones that need the embedding model are #[ignore]
rustPlatform.buildRustPackage {
  pname = "sand";
  version = (lib.importTOML ../Cargo.toml).package.version;

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../src
      ../benches
      ../tests
    ];
  };

  cargoLock.lockFile = ../Cargo.lock;

  # cargoSetupHook makes libsqlite3-sys link the system sqlite library
  nativeBuildInputs = [
    pkg-config
  ];
  buildInputs = [
    sqlite
  ];

  meta = {
    description = "Semantic memory for AI agents - local-first, MCP-native";
    homepage = "https://github.com/fosskar/sand";
    license = lib.licenses.mit;
    mainProgram = "sand";
  };
}
