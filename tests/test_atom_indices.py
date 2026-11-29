"""Regression checks for neighbor atom indices in generated molecules."""

import pickle
import unittest

import numpy as np

import oddt


def generated_molecule(size):
    """Build isolated carbons with bonds at ordinary and int16-boundary indices."""
    bonds = [(0, 1), (32766, 32767), (32767, 32768), (32768, 32769)]
    if oddt.toolkit.backend == "ob":
        native = oddt.toolkit.ob.OBMol()
        native.BeginModify()
        for index in range(size):
            atom = native.NewAtom()
            atom.SetAtomicNum(6)
            atom.SetVector(float(index), 0.0, 0.0)
        for first, second in bonds:
            native.AddBond(first + 1, second + 1, 1)
        native.EndModify()
        for atom in oddt.toolkit.ob.OBMolAtomIter(native):
            atom.SetImplicitHCount(4 - atom.GetExplicitDegree())
    else:
        chem = oddt.toolkit.Chem
        editable = chem.RWMol()
        for _ in range(size):
            editable.AddAtom(chem.Atom(6))
        for first, second in bonds:
            editable.AddBond(first, second, chem.BondType.SINGLE)
        native = editable.GetMol()
        chem.SanitizeMol(native)
        conformer = chem.Conformer(size)
        for index in range(size):
            conformer.SetAtomPosition(index, (float(index), 0.0, 0.0))
        native.AddConformer(conformer)
    return oddt.toolkit.Molecule(native)


class NeighborAtomIndexTests(unittest.TestCase):
    def test_large_neighbor_indices_are_not_wrapped(self):
        molecule = generated_molecule(32770)
        atoms = molecule.atom_dict
        expected = {
            0: [1],
            1: [0],
            32766: [32767],
            32767: [32766, 32768],
            32768: [32767, 32769],
            32769: [32768],
        }
        self.assertEqual(atoms["neighbors_id"].dtype, np.dtype(np.int32))
        for index, neighbors in expected.items():
            with self.subTest(atom=index):
                valid = np.isfinite(atoms[index]["neighbors"]).all(axis=1)
                stored = atoms[index]["neighbors_id"][valid]
                np.testing.assert_array_equal(np.sort(stored), neighbors)
                self.assertTrue(np.all(stored >= 0))
                self.assertTrue(np.all(stored < len(atoms)))
                np.testing.assert_array_equal(atoms[index]["neighbors"][valid], atoms["coords"][stored])
                np.testing.assert_array_equal(atoms[index]["neighbors_id"][~valid], 0)
        restored = pickle.loads(pickle.dumps(atoms, protocol=pickle.HIGHEST_PROTOCOL))
        self.assertEqual(restored.dtype, atoms.dtype)
        np.testing.assert_array_equal(restored["neighbors_id"], atoms["neighbors_id"])

    def test_ordinary_neighbors_and_molecule_serialization(self):
        molecule = oddt.toolkit.readstring("smi", "CCO")
        atoms = molecule.atom_dict
        for index, expected in enumerate(([1], [0, 2], [1])):
            valid = np.isfinite(atoms[index]["neighbors"]).all(axis=1)
            np.testing.assert_array_equal(np.sort(atoms[index]["neighbors_id"][valid]), expected)
            np.testing.assert_array_equal(atoms[index]["neighbors_id"][~valid], 0)
        restored = pickle.loads(pickle.dumps(molecule, protocol=pickle.HIGHEST_PROTOCOL))
        for field in atoms.dtype.names:
            np.testing.assert_array_equal(restored.atom_dict[field], atoms[field])


if __name__ == "__main__":
    unittest.main()
