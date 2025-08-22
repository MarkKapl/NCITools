import os
import numpy as np
from ase import Atoms
from ase.io.proteindatabank import read_proteindatabank

protein = r"C:\Users\User\Navuka\Proteins_NCI_analysis\UBQ_struct\1ubq_with_h.pdb"

def read_structure(file):

    ext = os.path.splitext(file)[1]
    if ext == ".pdb":

        pdb_file = read_proteindatabank(file)

        return pdb_file

    else:
        print("Unrecognised file type", ext)


ubq = read_structure(protein)
print(ubq)


