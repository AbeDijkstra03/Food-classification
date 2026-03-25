import subprocess
import sys

# Seeds die we gaan testen voor een robuust gemiddelde op je poster
SEEDS = [42, 123, 999]


def run_experiment():
    print(f"Starting experiment with {len(SEEDS)} seeds...")

    for i, seed in enumerate(SEEDS):
        print("\n" + "=" * 50)
        print(f"  RUN {i+1}/{len(SEEDS)} | SEED: {seed}")
        print("=" * 50 + "\n")

        # We roepen het bestaande train.py script aan met de specifieke seed
        # We voegen eventuele extra argumenten toe die via de CLI zijn meegegeven
        cmd = [
            "python",
            "experiments/train.py",
            f"seed={seed}",
            "task_name="
            + (sys.argv[1] if len(sys.argv) > 1 else "experiment")
            + "_seed_"
            + str(seed),
        ]

        # Voeg extra Hydra overrides toe die de gebruiker meegeeft
        if len(sys.argv) > 2:
            cmd.extend(sys.argv[2:])

        try:
            subprocess.run(cmd, check=True)
            print(f"\n[SUCCESS] Completed seed {seed}")
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Seed {seed} failed with exit code {e.returncode}")
            # We gaan door naar de volgende seed, zelfs als er één faalt
            continue

    print("\n" + "=" * 50)
    print("  ALL SEED RUNS COMPLETED!")
    print("  Check your MLFlow dashboard for the results.")
    print("=" * 50)


if __name__ == "__main__":
    run_experiment()
