def main() -> None:
    from config import get_config
    from pipeline import run_pipeline

    run_pipeline(get_config())


if __name__ == "__main__":
    main()


