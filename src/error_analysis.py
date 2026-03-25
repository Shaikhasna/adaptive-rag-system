def analyze_errors(results):
    errors = []

    for r in results:
        if r["ground_truth"].lower() not in r["adaptive_pred"].lower():
            errors.append(r)

    print("\n❌ Error Analysis:")
    for e in errors:
        print("\n----------------------")
        print("Q:", e["question"])
        print("GT:", e["ground_truth"])
        print("Pred:", e["adaptive_pred"])

    print(f"\nTotal Errors: {len(errors)}")