class Ospop < Formula
  desc "Weight programming for humans and agents: 1.58-bit ternary PTQ, Hadamard, Any-Rate, DWM/DWMIP, LoopKit, Ultra-p/q-MaxText & MoE, MCP"
  homepage "https://8b-is.github.io/omnispherepop/"
  url "https://github.com/8b-is/omnispherepop/archive/refs/tags/v1.15.0.tar.gz"
  license any_of: ["MIT", "Apache-2.0"]
  head "https://github.com/8b-is/omnispherepop.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/ospop-cli")
    system "cargo", "install", *std_cargo_args(path: "crates/ospop-mcp")
  end

  test do
    output = shell_output("#{bin}/ospop --json inspect")
    assert_match "ospop.snapshot.v1", output
    dwm_out = shell_output("#{bin}/ospop --json dwm --tensor layer.weight --alpha 0.6")
    assert_match "ospop.dwm.evidence.v1", dwm_out
  end
end
