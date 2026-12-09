"""Shared validation of archived collision evidence before environment setup."""
import json
import numpy as np

from ..contracts.doors import profile_digest
from ..artifacts.layout import sha256_file


def verify_navigation_evidence(navigation, dataset, scene_id, config):
    """Attach evidence only after verifying scene, setup, grid and robot identity."""
    navigation.pop('verified_physx_occupancy', None)
    if 'physx_occupancy_json' in navigation:
        evidence = json.loads(str(navigation['physx_occupancy_json']))
        setup = json.loads(str(navigation['environment_setup_json']))
        radius_matches = np.isclose(evidence['robot_radius_m'], config.robot_radius, rtol=0)
        if 'navigation_derivation_json' in navigation:
            import hashlib
            from .robot_body import robot_identity_for_config
            derivation = json.loads(str(navigation['navigation_derivation_json']))
            radius_matches = (
                derivation.get('method') == 'reinflate_full_cell_evidence_v1'
                and evidence.get('sampling') == 'full_cell_overlap_and_center_floor_support_v3_coplanar_kinematic_initial'
                and derivation.get('source_evidence_sha256') == hashlib.sha256(
                    str(navigation['physx_occupancy_json']).encode()).hexdigest()
                and derivation.get('source_radius_m') == evidence['robot_radius_m']
                and derivation.get('target_radius_m') == config.robot_radius
                and derivation.get('target_profile') == robot_identity_for_config(config)
                and float(navigation['robot_radius']) == config.robot_radius)
        provenance = evidence['inputs']
        if (provenance != dict(setup['inputs'], environment_setup_sha256=profile_digest(setup))
                or setup != dataset.scene_build(scene_id)['environment_setup']
                or provenance['scene_usdz_sha256'] != sha256_file(dataset.scene_asset(scene_id))
                or provenance["scene_metainfo_sha256"] != sha256_file(dataset.scene_metadata_path(scene_id))
                or evidence['scene_id'] != scene_id
                or not np.array_equal(evidence['origin_xy'], navigation['origin_xy'])
                or (evidence['height'], evidence['width']) != navigation['static_occupancy'].shape
                or not np.isclose(evidence['resolution'], float(navigation['resolution']), rtol=0)
                or not radius_matches
                or not np.isclose(evidence['robot_height_m'], config.camera_height, rtol=0)):
            raise ValueError('PhysX occupancy is incompatible with the scene or robot')
        navigation['verified_physx_occupancy'] = evidence
