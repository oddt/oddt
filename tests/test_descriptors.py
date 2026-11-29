import os
from functools import partial

from numpy.testing import assert_array_equal

import oddt
from oddt.fingerprints import ECFP, sparse_to_dense
from oddt.scoring import descriptors

test_data_dir = os.path.dirname(os.path.abspath(__file__))
actives_sdf = os.path.join(test_data_dir, "data", "dude", "xiap", "actives_docked.sdf")
receptor_pdb = os.path.join(test_data_dir, "data", "dude", "xiap", "receptor_rdkit.pdb")


def test_atoms_by_type():
    mol = next(oddt.toolkit.readfile("sdf", actives_sdf))

    for mode, types, num_atoms in (
        ("atomic_nums", (6, 7, 8), (33, 4, 4)),
        (
            "atom_types_sybyl",
            ("C.ar", "C.2", "C.3", "N.3", "N.am", "O.3", "O.2"),
            (12, 3, 18, 1, 3, 1, 3),
        ),
        ("atom_types_ad4", ("A", "C", "N", "OA"), (12, 21, 4, 4)),
    ):

        types_dict = descriptors.atoms_by_type(mol.atom_dict, types=types, mode=mode)
        for t, n in zip(types, num_atoms):
            assert t in types_dict
            assert len(types_dict[t]) == n


def test_close_contacts_descriptor():
    ligands = list(oddt.toolkit.readfile("sdf", actives_sdf))
    rec = next(oddt.toolkit.readfile("pdb", receptor_pdb))
    rec.protein = True
    rec.addh()

    for cutoff, num_contacts in (
        (4, 6816),
        ([4], 6816),
        ([2, 4], 6816),
        ([[1, 2], [3, 4]], 6304),
    ):
        contacts_descriptor = descriptors.close_contacts_descriptor(
            cutoff=cutoff, ligand_types=[6, 7, 8], protein_types=[6, 7, 8]
        )
        length = len(contacts_descriptor.cutoff) * 9
        assert len(contacts_descriptor) == length

        contacts = contacts_descriptor.build(ligands, protein=rec)
        assert contacts.shape, len(ligands) == length
        assert contacts.sum() == num_contacts


def test_close_contacts_descriptor_single_interval():
    ligands = list(oddt.toolkit.readfile("sdf", actives_sdf))
    rec = next(oddt.toolkit.readfile("pdb", receptor_pdb))
    rec.protein = True
    rec.addh()

    for cutoff in ([3, 4], [[3, 4]]):
        desc = descriptors.close_contacts_descriptor(cutoff=cutoff, ligand_types=[6, 7, 8], protein_types=[6, 7, 8])
        assert len(desc) == 9
        contacts = desc.build(ligands, protein=rec)
        assert contacts.shape == (len(ligands), 9)
        assert contacts.sum() == 6304

    def single_carbon(x):
        return oddt.toolkit.readstring(
            "sdf",
            f"\n     RDKit          3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
            f"{x:10.4f}    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n",
        )

    origin = single_carbon(0.0)
    for cutoff in ([2, 4], [[2, 4]]):
        desc = descriptors.close_contacts_descriptor(cutoff=cutoff, ligand_types=[6], protein_types=[6])
        assert desc.build(origin, protein=single_carbon(1.5)).item() == 0
        assert desc.build(origin, protein=single_carbon(2.0)).item() == 0
        assert desc.build(origin, protein=single_carbon(3.0)).item() == 1
        assert desc.build(origin, protein=single_carbon(4.0)).item() == 1
        assert desc.build(origin, protein=single_carbon(4.1)).item() == 0


def test_universal_descriptor_sparse():
    mol = oddt.toolkit.readstring("smi", "CCO")
    descriptor = descriptors.universal_descriptor(partial(ECFP, size=1024), shape=1024, sparse=True)
    expected = sparse_to_dense(ECFP(mol, size=1024), size=1024)

    single = descriptor.build(mol)
    assert single.format == "csr"
    assert single.shape == (1, 1024)
    assert_array_equal(single.toarray(), [expected])

    batch = descriptor.build(iter([mol, mol]))
    assert batch.format == "csr"
    assert batch.shape == (2, 1024)
    assert_array_equal(batch.toarray(), [expected, expected])
