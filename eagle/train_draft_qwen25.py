try:
    from .traineagle3.main import main
except ImportError:
    try:
        from traineagle3.main import main
    except ImportError as exc:
        def main():
            raise RuntimeError(
                "DeepSpeed training entrypoint is unavailable. "
                "Install `deepspeed` in the active environment before running this script."
            ) from exc

if __name__ == "__main__":
    main()
