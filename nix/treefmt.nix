{
  pkgs,
  ...
}:
{
  runtimeInputs = [
    pkgs.nixfmt-rs
    pkgs.rustfmt
    pkgs.shellcheck
    pkgs.shfmt
  ];

  settings.formatter = {
    nixfmt = {
      command = "nixfmt";
      includes = [ "*.nix" ];
    };
    rustfmt = {
      command = "rustfmt";
      options = [
        "--config"
        "skip_children=true"
        # match Cargo.toml so treefmt orders imports the way cargo fmt does
        "--edition"
        "2024"
      ];
      includes = [ "*.rs" ];
    };
    shellcheck = {
      command = "shellcheck";
      includes = [
        "*.sh"
        "*.bash"
        "*.envrc"
        "*.envrc.*"
      ];
    };
    shfmt = {
      command = "shfmt";
      options = [ "-w" ];
      includes = [
        "*.sh"
        "*.bash"
        "*.envrc"
        "*.envrc.*"
      ];
    };
  };
}
