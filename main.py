from core.orchestrator import luxion_brain


def main() -> None:
    print("=== Luxion AI Autonomous System (Phase 5) ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Shutting down Luxion.")
            break

        result = luxion_brain.invoke(
            {"user_input": user_input, "route": "", "response": ""}
        )
        print(f"\n[Luxion -> {result['route']}]")
        print(result["response"])
        print("-" * 50)


if __name__ == "__main__":
    main()
