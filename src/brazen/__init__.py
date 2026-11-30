"""Rigid-body trees with contacts for the Metal solver, validated against MuJoCo.

model.py/export.py turn a compiled MuJoCo scene (arms with grippers, free parts, mocap
fixtures) into link trees; kinematics.py and dynamics.py are the float64 golden of the
smooth dynamics.
"""
