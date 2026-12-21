"""Local sensor/peg axes for the original separated translation phases."""
import numpy as np

# Measured aligned sensor map, identical to rotate_aligned_wrench.
ALIGNED_SENSOR_TO_BASE = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])


def fbta_moments_in_tilt_axes(yaw_compensated_wrench):
    """Express the legacy yaw-compensated moments on the aligned tilt axes."""
    return ALIGNED_SENSOR_TO_BASE[:2, :2] @ np.asarray(yaw_compensated_wrench)[3:5]


def sensor_axes_in_base(rotation, aligned_rotation):
    """Columns are the physically verified sensor +X,+Y,+Z in base axes."""
    rotation=np.asarray(rotation,dtype=float)
    aligned=np.asarray(aligned_rotation,dtype=float)
    result=rotation@aligned.T@ALIGNED_SENSOR_TO_BASE
    if (result.shape!=(3,3) or not np.isfinite(result).all()
            or not np.allclose(result.T@result,np.eye(3),atol=.005)):
        raise ValueError("Invalid measured sensor frame")
    return result


def lateral_components(sensor, base, *, sequential):
    """Original ordinary XY force gate in the sensor frame; legacy comparison optional."""
    source = sensor if sequential else base
    if source is None:
        raise ValueError("Missing force for ordinary lateral control")
    f=np.asarray(source,dtype=float)[:2]
    if f.shape!=(2,) or not np.isfinite(f).all():
        raise ValueError("Invalid lateral force")
    return f


def local_tangent_from_base_xy(xy, rotation):
    """Keep the requested camera/base XY projection; zero peg-axis motion."""
    xy=np.asarray(xy,dtype=float)[:2]
    down=np.asarray(rotation,dtype=float)[:,2]
    if -down[2]<.97 or xy.shape!=(2,):
        raise ValueError("Local XY requires near-vertical peg")
    return np.r_[xy,-np.dot(down[:2],xy)/down[2]]


def local_axial_from_world_z(vz, rotation):
    """World Z speed expressed entirely on the live peg's local Z axis."""
    down=np.asarray(rotation,dtype=float)[:,2]
    if -down[2]<.97:
        raise ValueError("Local Z requires near-vertical peg")
    return down*(float(vz)/down[2])


def segmented_surface_command(xy, vz, pressure, rotation):
    """Choose one motion phase. Never add independent axial speed to XY."""
    # Recontact or significant excess pressure takes the local Z phase.
    if abs(vz)>1e-9 and (pressure<1. or pressure>=3.):
        return local_axial_from_world_z(vz,rotation),"z"
    return local_tangent_from_base_xy(xy,rotation),"xy"
