from .models import OrbitalElements, SatelliteInput, Vector3D


def create_manual_input(
    satellite_name=None,
    epoch=None,
    coordinate_frame=None,
    position=None,
    velocity=None,
    orbital_elements=None,
    time_scale=None,
):

    position_vector = Vector3D(**position) if position is not None else None

    velocity_vector = Vector3D(**velocity) if velocity is not None else None

    elements = (
        OrbitalElements(**orbital_elements)
        if orbital_elements is not None
        else OrbitalElements()
    )

    return SatelliteInput(
        satellite_name=satellite_name,
        epoch=epoch,
        time_scale=time_scale,
        coordinate_frame=coordinate_frame,
        position_m=position_vector,
        velocity_m_s=velocity_vector,
        orbital_elements=elements,
        source_format="manual",
    )
