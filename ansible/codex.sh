sudo apt update
sudo apt install -y curl ca-certificates


curl -fsSL https://chatgpt.com/codex/install.sh | sh

exec bash -l

command -v codex
codex --version

codex login --device-auth


codex login status

codex app-server --help

bash -lc 'command -v codex && codex --version'



