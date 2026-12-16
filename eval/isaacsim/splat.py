"""Front-to-back Gaussian opacity depth, using the renderer's existing Warp runtime."""
import numpy as np
import warp as wp


wp.set_module_options({"enable_backward": False})
TILE = 8
# A tile occupies a disjoint interval in the sort key. The camera far plane is 100 m.
STRIDE = 128


@wp.struct
class Footprint:
    center: wp.vec3
    conic: wp.vec3
    slope: wp.vec2
    opacity: float


@wp.kernel
def _project(centers: wp.array(dtype=wp.vec4), axes: wp.array(dtype=wp.mat33),
             rotation: wp.mat33, translation: wp.vec3, intrinsics: wp.vec4, width: int, height: int,
             projected: wp.array(dtype=Footprint), boxes: wp.array(dtype=wp.vec4i), counts: wp.array(dtype=int)):
    i = wp.tid()
    counts[i] = 0
    g = centers[i]
    p = rotation * wp.vec3(g[0], g[1], g[2]) + translation
    z = p[2]
    if z <= 0.02 or z >= 100.0:
        return
    rx = p[0] / z
    ry = p[1] / z
    if wp.abs(rx) > 2.0 or wp.abs(ry) > 1.35:
        return
    x = intrinsics[0] * rx + intrinsics[2]
    y = intrinsics[1] * ry + intrinsics[3]

    # Project each principal axis through the pinhole Jacobian. The 2D covariance
    # is the Gram matrix of u and v with a sub-pixel low-pass term.
    basis = axes[i]
    d = basis * rotation[2]
    u = (basis * rotation[0] - rx * d) * (intrinsics[0] / z)
    v = (basis * rotation[1] - ry * d) * (intrinsics[1] / z)
    a = wp.dot(u, u) + 0.3
    b = wp.dot(u, v)
    c = wp.dot(v, v) + 0.3
    det = a * c - b * b
    if det <= 0.0:
        return
    radius2 = wp.min(9.0, 2.0 * wp.log(g[3] * 255.0))
    rw = wp.sqrt(a * radius2)
    rh = wp.sqrt(c * radius2)
    if x + rw < 0.5 or y + rh < 0.5 or x - rw >= float(width) or y - rh >= float(height):
        return
    x0 = wp.max(0, int((x - rw) / float(TILE)))
    y0 = wp.max(0, int((y - rh) / float(TILE)))
    x1 = wp.min(width // TILE - 1, int((x + rw) / float(TILE)))
    y1 = wp.min(height // TILE - 1, int((y + rh) / float(TILE)))
    conic = wp.vec3(c, -b, a) / det
    du = wp.dot(u, d)
    dv = wp.dot(v, d)
    slope = wp.vec2(du * conic[0] + dv * conic[1], du * conic[1] + dv * conic[2]) / z
    projected[i] = Footprint(wp.vec3(x, y, z), conic, slope, g[3])
    boxes[i] = wp.vec4i(x0, y0, x1, y1)
    counts[i] = (x1 - x0 + 1) * (y1 - y0 + 1)


@wp.kernel
def _bin(projected: wp.array(dtype=Footprint), boxes: wp.array(dtype=wp.vec4i),
         ends: wp.array(dtype=int), columns: int, keys: wp.array(dtype=wp.float64), ids: wp.array(dtype=int)):
    i = wp.tid()
    start = int(0)
    if i > 0:
        start = ends[i - 1]
    if start == ends[i]:
        return
    rect = boxes[i]
    depth = wp.float64(projected[i].center[2])
    for y in range(rect[1], rect[3] + 1):
        for x in range(rect[0], rect[2] + 1):
            keys[start] = wp.float64((y * columns + x) * STRIDE) + depth
            ids[start] = i
            start += 1


@wp.kernel
def _ranges(keys: wp.array(dtype=wp.float64), count: int, offsets: wp.array(dtype=int)):
    tile = wp.tid()
    key = wp.float64(tile * STRIDE)
    # Warp's lower_bound clamps to the last index, but tile ends are exclusive.
    offsets[tile] = count if key > keys[count - 1] else wp.lower_bound(keys, 0, count, key)


@wp.kernel
def _surface(projected: wp.array(dtype=Footprint), ids: wp.array(dtype=int),
             offsets: wp.array(dtype=int), columns: int, out: wp.array2d(dtype=float)):
    # Adjacent threads walk the same sorted splats in one 8 x 8 tile.
    tid = wp.tid()
    tile = tid // (TILE * TILE)
    x = tile % columns * TILE + tid % TILE
    y = tile // columns * TILE + (tid // TILE) % TILE
    trans = float(1.0)
    mean = float(0.0)
    median = float(0.0)
    peak = float(0.0)
    max_weight = float(0.0)
    surface = float(0.0)
    total = float(0.0)
    for j in range(offsets[tile], offsets[tile + 1]):
        g = projected[ids[j]]
        u = float(x) + 0.5 - g.center[0]
        v = float(y) + 0.5 - g.center[1]
        q = u * (u * g.conic[0] + 2.0 * v * g.conic[1]) + v * v * g.conic[2]
        if q > 9.0:
            continue
        alpha = wp.min(0.999, g.opacity * wp.exp(-0.5 * q))
        if alpha < 1.0 / 255.0:
            continue
        weight = trans * alpha
        z = g.center[2] / wp.clamp(1.0 - wp.dot(g.slope, wp.vec2(u, v)), 0.5, 2.0)
        mean += weight * z
        if weight > max_weight:
            peak = z
            max_weight = weight
        trans *= 1.0 - alpha
        # Average near the first surface to cross 50% opacity, without smearing
        # depth across a second surface behind it.
        if median == 0.0 and trans <= 0.5:
            median = z
        if median > 0.0 and wp.abs(z - median) < 0.025 * median + 0.004:
            surface += weight * z
            total += weight
        if trans < 0.001:
            break
    opacity = 1.0 - trans
    if opacity < 0.06:
        out[y, x] = 0.0
        return
    depth = peak
    if total > 0.0:
        depth = surface / total
    if median > 0.0 and wp.abs(mean / opacity - depth) < 0.018 * depth + 0.0035:
        depth = mean / opacity
    out[y, x] = depth


class OpacityDepth:
    """Keep static Gaussian data and reusable projection buffers on one device."""

    def __init__(self, centers, axes, intrinsics, width, height, device):
        if width % TILE or height % TILE or len(centers) != len(axes) or not len(centers):
            raise ValueError("Invalid tile geometry or Gaussian count")
        self.width, self.height = width, height
        self.columns = width // TILE
        self.intrinsics = wp.vec4(*intrinsics)
        self.device = device
        n = len(centers)
        with wp.ScopedDevice(device):
            self.centers = wp.array(centers, dtype=wp.vec4)
            self.axes = wp.array(axes, dtype=wp.mat33)
            self.projected = wp.empty(n, dtype=Footprint)
            self.boxes = wp.empty(n, dtype=wp.vec4i)
            self.counts = wp.empty(n, dtype=int)
            self.ends = wp.empty(n, dtype=int)
            self.offsets = wp.empty(self.columns * (height // TILE) + 1, dtype=int)
            self.output = wp.empty((height, width), dtype=float)
            self.keys = self.ids = None

    def render(self, view):
        rotation = wp.mat33(*view[:, :3].flatten())
        translation = wp.vec3(*view[:, 3])
        n = len(self.centers)
        with wp.ScopedDevice(self.device):
            wp.launch(_project, n, inputs=[self.centers, self.axes, rotation, translation, self.intrinsics,
                                          self.width, self.height, self.projected, self.boxes, self.counts])
            wp.utils.array_scan(self.counts, self.ends)
            count = int(self.ends[n - 1:n].numpy()[0])
            if count == 0:
                return np.zeros((self.height, self.width), np.float32)
            if not 0 < count <= 40_000_000:
                raise ValueError(f"Invalid Gaussian tile intersection count {count}")
            if self.keys is None or self.keys.size < 2 * count:
                # Warp's sort uses the second half as scratch. Reserve some space for camera motion.
                capacity = 2 * (count + count // 4)
                self.keys = wp.empty(capacity, dtype=wp.float64)
                self.ids = wp.empty(capacity, dtype=int)
            wp.launch(_bin, n, inputs=[self.projected, self.boxes, self.ends, self.columns, self.keys, self.ids])
            # Kit also ships Warp 1.13, whose 64-bit radix sort takes int64.
            # Positive IEEE doubles have the same order when read as signed integers.
            wp.utils.radix_sort_pairs(self.keys.view(wp.int64), self.ids, count)
            wp.launch(_ranges, self.offsets.size, inputs=[self.keys, count, self.offsets])
            wp.launch(_surface, self.width * self.height,
                      inputs=[self.projected, self.ids, self.offsets, self.columns, self.output])
            return self.output.numpy()
