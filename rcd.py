import subprocess
import argparse


def run_command(command: str) -> None:
    subprocess.run(command, shell=True, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch voice-assistant components")
    parser.add_argument("--slt", action="store_true", help="Run the Streamlit test bench")
    parser.add_argument("--pipeline", action="store_true", help="Run the CLI pipeline (ASR -> LLM -> TTS)")
    parser.add_argument("--tts", action="store_true", help="Run the TTS CLI directly (code_switch_tts_v3.py)")
    parser.add_argument("--venv", action="store_true", help="run short command for activating venv")
    parser.add_argument("--lc", action="store_true", help="Deploy the voice assistant")
    args, extra = parser.parse_known_args()
    extra_str = " ".join(extra)

    if args.slt:
        run_command("uv run streamlit run streamlit_app.py")
    if args.pipeline:
        run_command(f"uv run python pipeline.py {extra_str}".strip())
    if args.tts:
        run_command(f"uv run python code_switch_tts_v3.py {extra_str}".strip())
    if args.venv:
        run_command("source .venv/bin/activate")
    if args.lc:
        run_command("uv run streamlit run live_assistant.py --server.port 8502 --server.address 0.0.0.0 --server.headless true")

    if not (args.slt or args.pipeline or args.tts or args.venv or args.lc):
        parser.print_help()


if __name__ == "__main__":
    main()
