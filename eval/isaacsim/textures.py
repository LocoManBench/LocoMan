"""Bridge MuJoCo's generated texture coordinates to portable USD meshes.

MuJoCo uses OpenGL object-linear coordinates for primitives and UV-less meshes,
and direction sampling for cube maps. USD PreviewSurface needs explicit 2D UVs.
Export the compiled pixels (including gridlayout, flips and builtin textures),
and split triangles at cube-face boundaries before mapping a padded 3x2 atlas.
The source MJCF, textures, meshes and recorded poses are never modified.

Mapping reference: MuJoCo 3.2 src/render/render_gl3.c:settexture and
src/render/render_context.c:mjr_uploadTexture (Apache-2.0).
"""
from functools import wraps
from pathlib import Path
import hashlib

import numpy as np

PAD = 8


def compiled(data):
    if data.model is None:
        data.model = data.spec.compile()
    return data.model


def cube_atlas(pixels):
    """Input: six GL faces in +X,-X,+Y,-Y,+Z,-Z order, row zero at t=0."""
    width = pixels.shape[1]
    faces = (np.repeat(pixels[None], 6, axis=0) if pixels.shape[0] == width
             else pixels.reshape(6, width, width, -1))
    tile = width + 2 * PAD
    atlas = np.zeros((2 * tile, 3 * tile, pixels.shape[-1]), dtype=np.uint8)
    for i, face in enumerate(faces):
        x, y = (i % 3) * tile, (i // 3) * tile
        atlas[y:y+tile, x:x+tile] = np.pad(face, ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
    return atlas[::-1].copy()  # PNG row zero is the top, GL row zero the bottom.


def export_texture(texture, data):
    import mujoco
    from PIL import Image
    from pxr import Sdf
    from mujoco_usd_converter._impl.data import Tokens
    model = compiled(data)
    tid = model.texture(texture.name).id
    width, height = int(model.tex_width[tid]), int(model.tex_height[tid])
    channels = int(model.tex_nchannel[tid])
    offset = int(model.tex_adr[tid])
    pixels = model.tex_data[offset:offset+width*height*channels].reshape(height, width, channels)
    if texture.type == mujoco.mjtTexture.mjTEXTURE_CUBE:
        pixels = cube_atlas(pixels)
    elif texture.type != mujoco.mjtTexture.mjTEXTURE_2D:
        raise ValueError(f'Unsupported task texture: {texture.name}: {texture.type}')
    root = Path(data.libraries[Tokens.Materials].GetRootLayer().identifier).parent
    folder = root / Tokens.Textures
    folder.mkdir(exist_ok=True)
    # Content identity prevents basename collisions between snapshot assets.
    key = hashlib.sha256(pixels.tobytes()).hexdigest()[:20]
    target = folder / f'mujoco_{width}_{height}_{key}.png'
    if not target.exists():
        Image.fromarray(pixels.squeeze(-1) if channels == 1 else pixels).save(target)
    return Sdf.AssetPath('./' + target.relative_to(root).as_posix())


def _revolve(profile, n=128):
    """Return triangle positions, normals, and native object texture positions.

    Each ring is (radius, z, normal_radius, normal_z, texture_radius, texture_z).
    Separate strips preserve cap and hemisphere texture seams.
    """
    angle = np.arange(n+1) * (2*np.pi/n)
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    positions, normals, coordinates = [], [], []
    for low, high in zip(profile[:-1], profile[1:]):
        rings = []
        for r, z, nr, nz, tr, tz in (low, high):
            rings.append(np.concatenate([np.c_[r*circle, np.full(n+1,z)],
                                         np.c_[nr*circle, np.full(n+1,nz)],
                                         np.c_[tr*circle, np.full(n+1,tz)]],axis=1))
        a, b = rings
        triangles = np.stack([np.stack([a[:-1],a[1:],b[1:]],axis=1),
                              np.stack([a[:-1],b[1:],b[:-1]],axis=1)],axis=1).reshape(-1,3,9)
        good = np.linalg.norm(np.cross(triangles[:,1,:3]-triangles[:,0,:3],
                                       triangles[:,2,:3]-triangles[:,0,:3]),axis=1) > 1e-14
        triangles = triangles[good]
        positions.append(triangles[:,:,:3]); normals.append(triangles[:,:,3:6]); coordinates.append(triangles[:,:,6:])
    return tuple(np.concatenate(items) for items in (positions, normals, coordinates))


def primitive_triangles(kind, size):
    import mujoco
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        scale=np.array([size[0] or 10,size[1] or 10,1])
        coords=np.array([[[-1,-1,0],[1,-1,0],[1,1,0]],
                         [[-1,-1,0],[1,1,0],[-1,1,0]]],float)
        return coords*scale,np.broadcast_to([0.,0.,1.],coords.shape).copy(),coords,scale
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                            [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
        faces = np.array([[0,3,2],[0,2,1],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                          [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        coords = corners[faces]
        normals = np.cross(coords[:,1]-coords[:,0],coords[:,2]-coords[:,0])
        normals /= np.linalg.norm(normals,axis=1)[:,None]
        return coords*size, np.repeat(normals[:,None],3,axis=1), coords, np.asarray(size)
    radius, height = float(size[0]), float(size[1])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        chunks = [_revolve([(radius,-height,1,0,1,-1),(radius,height,1,0,1,1)]),
                  _revolve([(0,-height,0,-1,0,-1),(radius,-height,0,-1,1,-1)]),
                  _revolve([(radius,height,0,1,1,1),(0,height,0,1,0,1)])]
        return (*[np.concatenate([c[i] for c in chunks]) for i in range(3)], np.array([radius,radius,height]))
    if kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                mujoco.mjtGeom.mjGEOM_CAPSULE):
        capsule = kind == mujoco.mjtGeom.mjGEOM_CAPSULE
        scale = np.array([radius,radius,radius]) if kind != mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.asarray(size)
        chunks=[]
        for lower,upper,offset in ((-np.pi/2,0,-height if capsule else 0),
                                   (0,np.pi/2,height if capsule else 0)):
            profile=[(np.cos(t),np.sin(t),np.cos(t),np.sin(t),np.cos(t),np.sin(t))
                     for t in np.linspace(lower,upper,17)]
            p,n,c = _revolve(profile,64)
            p=p*scale; p[:,:,2]+=offset
            if capsule: c[:,:,2] += -1 if offset < 0 else 1
            n=n/scale; n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-30)
            chunks.append((p,n,c))
        if capsule:
            p,n,c=_revolve([(radius,-height,1,0,1,-1),
                            (radius,height,1,0,1,1)],64)
            chunks.append((p,n,c)); scale=np.array([radius,radius,height])
        return (*[np.concatenate([c[i] for c in chunks]) for i in range(3)], scale)
    raise ValueError(f'Cannot generate textured mesh for MuJoCo geom type {kind}')


def native_triangles(model, gid):
    import mujoco
    kind = model.geom_type[gid]
    if kind != mujoco.mjtGeom.mjGEOM_MESH:
        return primitive_triangles(kind, model.geom_size[gid])
    mid = model.geom_dataid[gid]
    start, count = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    faces = model.mesh_face[start:start+count]
    p = model.mesh_vert[model.mesh_vertadr[mid]+faces].astype(float)
    n = model.mesh_normal[model.mesh_normaladr[mid]+model.mesh_facenormal[start:start+count]].astype(float)
    if model.mesh_texcoordadr[mid] < 0:
        flat=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        flat/=np.maximum(np.linalg.norm(flat,axis=1)[:,None],1e-30)
        n=np.where((n*flat[:,None]).sum(axis=2)[:,:,None]<.8,flat[:,None],n)
    return p,n,p.copy(),model.geom_size[gid]


def _cube_face(coords):
    axis = np.argmax(np.abs(coords), axis=-1)
    value = np.take_along_axis(coords,axis[...,None],axis=-1)[...,0]
    return axis*2+(value<0)


def _clip(poly, plane):
    result=[]
    for a,b in zip(poly, np.roll(poly,-1,axis=0)):
        da,db=np.dot(a[6:],plane),np.dot(b[6:],plane)
        if da >= -1e-12: result.append(a)
        if (da < -1e-12) != (db < -1e-12):
            result.append(a+(b-a)*da/(da-db))
    return np.asarray(result)


def cube_uv_mesh(points, normals, coords, width):
    """Clip along the six direction cones; no triangle spans atlas tiles."""
    packed=np.concatenate([points,normals,coords],axis=-1)
    faces=_cube_face(coords)
    same=np.all(faces==faces[:,:1],axis=1)
    parts=[packed[same]]; ids=[faces[same,0]]
    for tri in packed[~same]:
        for face in range(6):
            axis=face//2; sign=1 if face%2==0 else -1
            poly=tri
            for other in range(3):
                if axis==other: continue
                for side in (-1,1):
                    plane=np.zeros(3);plane[axis]=sign;plane[other]=side
                    poly=_clip(poly,plane)
                    if len(poly)<3: break
                if len(poly)<3: break
            if len(poly)>=3:
                ts=np.array([[poly[0],poly[i],poly[i+1]] for i in range(1,len(poly)-1)])
                good=np.linalg.norm(np.cross(ts[:,1,:3]-ts[:,0,:3],ts[:,2,:3]-ts[:,0,:3]),axis=1)>1e-14
                parts.append(ts[good]);ids.append(np.full(good.sum(),face))
    triangles=np.concatenate(parts);ids=np.concatenate(ids)
    xyz=triangles[:,:,6:];uv=np.empty((*xyz.shape[:2],2))
    # OpenGL cube lookup sc/tc divided by major-axis magnitude.
    pairs=((2,-1,1,-1),(2,1,1,-1),(0,1,2,1),(0,1,2,-1),(0,1,1,-1),(0,-1,1,-1))
    tile=width+2*PAD
    for face,(a,sa,b,sb) in enumerate(pairs):
        mask=ids==face;v=xyz[mask];den=np.maximum(np.abs(v[:,:,face//2]),1e-30)
        st=np.stack([sa*v[:,:,a]/den,sb*v[:,:,b]/den],axis=-1)*.5+.5
        # Half-texel inset and padded borders prevent neighboring atlas faces
        # bleeding under bilinear filtering and ordinary mip levels.
        uv[mask]=(st*(width-1)+PAD+.5+np.array([face%3,face//3])*tile)/np.array([3*tile,2*tile])
    n=triangles[:,:,3:6];n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-30)
    return triangles[:,:,:3],n,uv


def converted_geometry(parent, name, geom, data):
    import mujoco
    import usdex.core
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    from mujoco_usd_converter._impl import geom as converter
    model=compiled(data);gid=geom.id
    material=data.spec.material(geom.material) if geom.material else None
    texture_name=material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] if material else ''
    texture=data.spec.texture(texture_name) if texture_name else None
    mid=model.geom_dataid[gid]
    replace=(geom.type==mujoco.mjtGeom.mjGEOM_CYLINDER or
             texture is not None and (texture.type==mujoco.mjtTexture.mjTEXTURE_CUBE or
             geom.type!=mujoco.mjtGeom.mjGEOM_MESH or model.mesh_texcoordadr[mid]<0))
    if not replace:
        return None
    p,n,c,visual_size=native_triangles(model,gid)
    uv=None
    if texture is not None:
        if texture.type==mujoco.mjtTexture.mjTEXTURE_CUBE:
            if material.texuniform: c=c*visual_size
            p,n,uv=cube_uv_mesh(p,n,c,int(model.tex_width[model.texture(texture.name).id]))
        else:
            scale=np.array(material.texrepeat,dtype=float)
            if geom.type==mujoco.mjtGeom.mjGEOM_MESH:
                scale/=np.maximum(visual_size[:2],1e-15)
            if material.texuniform: scale*=visual_size[:2]
            uv=c[:,:,:2]*np.array([.5,-.5])*scale-.5
            uv[:,:,1]=1-uv[:,:,1]  # native compiled pixels use top-first PNG rows
    mesh=UsdGeom.Mesh.Define(parent.GetStage(),parent.GetPath().AppendChild(name))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.reshape(-1,3).astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(p),3,dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(p.size//3,dtype=np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.reshape(-1,3).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*p.min(axis=(0,1))),Gf.Vec3f(*p.max(axis=(0,1)))])
    if uv is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1,2).astype(np.float32)))
    usdex.core.setLocalTransform(mesh.GetPrim(),Gf.Vec3d(*model.geom_pos[gid]),
                               Gf.Quatf(*model.geom_quat[gid]),Gf.Vec3f(1))
    converter.set_purpose(mesh,geom.group)
    source_name=converter.get_geom_name(geom)
    if source_name!=name: usdex.core.setDisplayName(mesh.GetPrim(),source_name)
    if geom.material: converter.bind_material(mesh,geom.material,data)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float,geom.rgba[:3]))]);mesh.CreateDisplayOpacityAttr([float(geom.rgba[3])])
    converter.apply_physics(mesh.GetPrim(),geom,data)
    mesh.GetPrim().SetCustomDataByKey('groot:textureMapping','cube_atlas' if texture is not None and
                                    texture.type==mujoco.mjtTexture.mjTEXTURE_CUBE else 'object_linear')
    return mesh


def override_geom_color(result, geom, data):
    """MuJoCo non-default geom RGBA overrides material RGBA, including alpha."""
    if not geom.material or np.array_equal(np.asarray(geom.rgba,dtype=np.float32),np.array([.5,.5,.5,1],dtype=np.float32)):
        return
    mat=data.spec.material(geom.material)
    if np.allclose(geom.rgba,mat.rgba,rtol=0,atol=1e-7): return
    import usdex.core
    from pxr import Gf, Sdf, UsdShade
    from mujoco_usd_converter._impl.data import Tokens
    stage=data.content[Tokens.Materials]
    scope=stage.GetDefaultPrim().GetChild(Tokens.Materials)
    ref=data.references[Tokens.Materials][geom.material]
    key=hashlib.sha256(np.asarray(geom.rgba,dtype=np.float32).tobytes()).hexdigest()[:10]
    name=ref.GetName()+'_geom_'+key
    material=UsdShade.Material(scope.GetChild(name))
    if not material:
        material=UsdShade.Material(usdex.core.defineReference(scope,ref,name))
        material.GetPrim().SetInstanceable(False)
        color=usdex.core.sRgbToLinear(Gf.Vec3f(*map(float,geom.rgba[:3])))
        surface=usdex.core.computeEffectivePreviewSurfaceShader(material)
        source=surface.GetInput('diffuseColor').GetConnectedSource()
        if source and UsdShade.Shader(source[0].GetPrim()).GetIdAttr().Get()=='UsdUVTexture':
            tex=UsdShade.Shader(source[0].GetPrim())
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color,1))
            tex.GetInput('fallback').Set(Gf.Vec4f(1))
        elif material.GetInput('diffuseColor'):
            material.GetInput('diffuseColor').Set(color)
        else:
            surface.GetInput('diffuseColor').Set(color)
        opacity=material.GetInput('opacity') or surface.GetInput('opacity')
        opacity.Set(float(geom.rgba[3]))
        material.GetPrim().SetCustomDataByKey('groot:sourceMaterial',geom.material)
        material.GetPrim().SetCustomDataByKey('groot:geomRgba',Gf.Vec4f(*map(float,geom.rgba)))
    usdex.core.bindMaterial(stage.OverridePrim(result.GetPath()),material)


def install_texture_mapping():
    from mujoco_usd_converter._impl import body, geom, material
    if getattr(geom.convert_geom,'_groot_texture_mapping',False): return
    original=geom.convert_geom
    @wraps(original)
    def convert_geom(parent,name,geom,data):
        import mujoco
        from pxr import UsdGeom
        if isinstance(geom,mujoco.MjsSite): return original(parent,name,geom,data)
        result=converted_geometry(parent,name,geom,data)
        if result is None: result=original(parent,name,geom,data)
        override_geom_color(result,geom,data)
        # MuJoCo resolves default classes before deciding visibility. Explicit
        # XML filtering alone misses collision meshes with inherited alpha=0;
        # RTX can render unbound displayOpacity=0 meshes as opaque occluders.
        rgba=geom.rgba
        if geom.material and np.array_equal(np.asarray(rgba,dtype=np.float32),
                                            np.array([.5,.5,.5,1],dtype=np.float32)):
            rgba=data.spec.material(geom.material).rgba
        if float(rgba[3])==0 and result:
            UsdGeom.Imageable(result.GetPrim()).MakeInvisible()
            result.GetPrim().SetCustomDataByKey('groot:nativeZeroAlpha',True)
        return result
    convert_geom._groot_texture_mapping=True
    geom.convert_geom=body.convert_geom=convert_geom
    material.convert_texture=export_texture
