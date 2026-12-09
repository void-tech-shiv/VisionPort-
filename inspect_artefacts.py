"""Session 7 compatibility entry point."""
import sys
from optimise.artefacts import main
if __name__=="__main__":
    sys.argv.insert(1,"inspect")
    main()
