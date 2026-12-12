export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


export PREFECT_HOME="$PROJECT_ROOT/.prefect"
export PREFECT_API_URL="http://127.0.0.1:4200/api"


if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
else
    echo "env.sh: .venv not found yet. Run ./setup.sh first." >&2
fi


