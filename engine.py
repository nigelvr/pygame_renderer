import time
from collections import namedtuple
from pathlib import Path
import numpy as np
from PIL import Image
import argparse
import pygame

def rot_x(angle):
    return np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle),  np.cos(angle)]
    ])

def rot_y(angle):
    return np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)]
    ])

def rot_z(angle):
    return np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle),  np.cos(angle), 0],
        [0, 0, 1]
    ])

class Camera:
    def __init__(self, focal_length, center):
        self.focal_length = focal_length
        self.center = center
        self.cmatrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ])

    def project(self, v):
        pt = self.cmatrix @ np.array([v[0], v[1], v[2]])
        return (pt[0]/pt[2], pt[1]/pt[2])

class Mesh:
    pass

class Face:
    pass

class ObjectLoader:
    def __init__(self, base_path, obj_filename):
        self.path = Path(base_path) / obj_filename
        self.vertices = np.empty((0, 3), dtype=float)
        self.uvs = []
        self.normals = []
        self.faces = []
        self.materials = {}

    def load(self):
        vertices = []
        with open(self.path, 'r') as file:
            current_material = None
            for line in file:
                if line.startswith('#'):
                    continue
                elif line.startswith('mtllib'):
                    mtl_path = line.split()[1]
                    mtl_path = Path(self.path).parent / mtl_path
                    self.materials = self.parse_mtl(mtl_path)
                elif line.startswith('v '):
                    vertex = list(map(float, line.split()[1:]))
                    if len(vertex) != 3:
                        raise ValueError(f"Expected 3 coordinates in vertex: {line.strip()}")
                    vertices.append(vertex)
                elif line.startswith('vt '):
                    self.uvs.append(list(map(float, line.split()[1:])))
                elif line.startswith('vn '):
                    self.normals.append(list(map(float, line.split()[1:])))
                elif line.startswith('usemtl'):
                    current_material = line.split()[1]
                elif line.startswith('f '):
                    face_vertices = []
                    face_uvs = []
                    face_normals = []
                    for v in line.split()[1:]:
                        vals = v.split('/')
                        face_vertices.append(int(vals[0]) - 1)
                        if len(vals) > 1 and vals[1]:
                            face_uvs.append(int(vals[1]) - 1)
                        if len(vals) > 2 and vals[2]:
                            face_normals.append(int(vals[2]) - 1)
                    self.faces.append(Face(face_vertices, face_uvs, face_normals, current_material))
        self.vertices = np.concatenate((self.vertices, np.asarray(vertices, dtype=float).reshape(-1, 3)))
        return self

    def parse_mtl(self, path):
        materials = {
            "base_path": Path(path).parent
        }
        with open(path, 'r') as file:
            current_material = None
            for line in file:
                if line.startswith('newmtl'):
                    current_material = line.split()[1]
                    materials[current_material] = {}
                elif current_material:
                    if line.startswith('map_Kd'):
                        materials[current_material]['diffuse'] = line.split()[1]
                    elif line.startswith('Ka'):
                        materials[current_material]['ambient'] = list(map(float, line.split()[1:]))
                    elif line.startswith('Ks'):
                        materials[current_material]['specular'] = list(map(float, line.split()[1:]))
        return materials

    def to_mesh(self):
        return Mesh(self.vertices, self.uvs, self.normals, self.faces, self.materials)

class Face:
    def __init__(self, vertices, uvs, normals, texture):
        self.vertices = vertices
        self.uvs = uvs
        self.normals = normals
        self.texture = texture

    def triangulate(self):
        # face is a polygon - triangulate it
        triangles = []
        for i in range(1, len(self.vertices) - 1):
            triangles.append(Face(
                [self.vertices[0], self.vertices[i], self.vertices[i + 1]],
                [self.uvs[0], self.uvs[i], self.uvs[i + 1]] if self.uvs else [],
                [self.normals[0], self.normals[i], self.normals[i + 1]] if self.normals else [],
                self.texture
            ))
        return triangles
    
class Mesh:
    def __init__(self, vertices, uvs, normals, faces, materials):
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape == (0,):
            vertices = vertices.reshape(0, 3)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("Vertices must be an array of 3-vectors")
        self.vertices = vertices
        self.uvs = uvs
        self.normals = normals
        self.faces = faces
        self.materials = {
            key: value.copy() if isinstance(value, dict) else value
            for key, value in materials.items()
        }
        self.textures = {}
        for key in set(self.materials.keys()) - {"base_path"}:
            if "diffuse" in self.materials[key]:
                path = Path(self.materials["base_path"]) / self.materials[key]["diffuse"]
                with Image.open(path) as image:
                    self.textures[key] = np.array(image.convert("RGB"))

    def scale(self, factor):
        self.vertices = self.vertices * factor
        return self

    def rot_x(self, angle):
        self.vertices = self.vertices @ rot_x(angle).T
        return self

    def rot_y(self, angle):
        self.vertices = self.vertices @ rot_y(angle).T
        return self

    def rot_z(self, angle):
        self.vertices = self.vertices @ rot_z(angle).T
        return self

    def translate(self, vector):
        self.vertices = self.vertices + np.asarray(vector)
        return self

    def triangulate(self):
        # return a new Mesh with triangulated faces
        new_faces = []
        for face in self.faces:
            new_faces.extend(face.triangulate())
        return Mesh(
            vertices=self.vertices,
            uvs=self.uvs,
            normals=self.normals,
            faces=new_faces,
            materials=self.materials
        )

def blit_face(screen, vec2_vertices):
    pygame.draw.polygon(screen, (255, 0, 0), vec2_vertices)
    pygame.draw.polygon(screen, (0, 0, 0), vec2_vertices, width=2)

def blit_face_texture(screen, face, mesh, camera, depth_buffer):
    vec2_vertices = [camera.project(mesh.vertices[idx]) for idx in face.vertices]
    uvs = [mesh.uvs[idx] for idx in face.uvs]
    p0, p1, p2 = vec2_vertices
    uv0, uv1, uv2 = uvs

    # bounding box of the triangle
    xmin = int(min(p0[0], p1[0], p2[0]))
    xmax = int(max(p0[0], p1[0], p2[0]))
    ymin = int(min(p0[1], p1[1], p2[1]))
    ymax = int(max(p0[1], p1[1], p2[1]))

    # barycentric determinant
    # the idea is to write p = l0 * p0 + l1 * p1 + l2 * p2 and solve for l0, l1, l2 using barycentric coordinates
    bary_det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
    if abs(bary_det) < 1e-8:
        return

    tex_height, tex_width = mesh.textures[face.texture].shape[:2]
    vertices_3d = [mesh.vertices[idx] for idx in face.vertices]
    z0, z1, z2 = [v[2] for v in vertices_3d]

    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):

            # Barycentric coordinates in screen space
            l0 = (
                (p1[1] - p2[1]) * (x - p2[0])
                + (p2[0] - p1[0]) * (y - p2[1])
            ) / bary_det

            l1 = (
                (p2[1] - p0[1]) * (x - p2[0])
                + (p0[0] - p2[0]) * (y - p2[1])
            ) / bary_det

            l2 = 1.0 - l0 - l1

            # Outside the triangle
            if l0 < 0 or l1 < 0 or l2 < 0:
                continue

            # Perspective-correct interpolation
            inv_z = l0 / z0 + l1 / z1 + l2 / z2

            if inv_z <= 0:
                continue

            # Depth test
            # do not redraw the 2d pixel if it has been covered by a closer fragment
            if inv_z <= depth_buffer[y, x]:
                continue
            depth_buffer[y, x] = inv_z

            u = (
                l0 * uv0[0] / z0
                + l1 * uv1[0] / z1
                + l2 * uv2[0] / z2
            ) / inv_z

            v = (
                l0 * uv0[1] / z0
                + l1 * uv1[1] / z1
                + l2 * uv2[1] / z2
            ) / inv_z

            # OBJ convention: v=0 is normally the bottom
            # PIL convention: y=0 is the top
            tx = int(u * (tex_width - 1))
            ty = int((1.0 - v) * (tex_height - 1))

            # Clamp to texture bounds
            tx = max(0, min(tex_width - 1, tx))
            ty = max(0, min(tex_height - 1, ty))

            color = mesh.textures[face.texture][ty, tx]

            screen.set_at(
                (x, y),
                tuple(int(c) for c in color)
            )

def draw_object_no_texture(screen, mesh, camera):
    for face in mesh.faces:
        vec2_vertices = [camera.project(mesh.vertices[idx]) for idx in face.vertices]
        blit_face(screen, vec2_vertices)

def draw_object(screen, mesh, camera, depth_buffer):
    for F in mesh.faces:
        blit_face_texture(screen, F, mesh, camera, depth_buffer)

# cli args
parser = argparse.ArgumentParser()
parser.add_argument('--base_path', type=str, default='./data/cube')
parser.add_argument('--obj_filename', type=str, default='cube.obj')
args = parser.parse_args()

# Setup screen and camera
WIDTH, HEIGHT = 800, 600
focal_length = 600
center = (WIDTH/2,HEIGHT/2)
camera = Camera(focal_length, center)
mesh = ObjectLoader(args.base_path, args.obj_filename).load().to_mesh()

# scale/transform it
print(np.mean(mesh.vertices, axis=0))
mesh = mesh.translate(-np.mean(mesh.vertices, axis=0)).scale(150) # center and scale the mesh
dist_vect = np.array([0, 0, 600], dtype=float)
mesh = mesh.translate(dist_vect) # move the mesh away from the camera along the z-axis
# triangulate it
mesh = mesh.triangulate()

# setup pygame
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("pygame renderer")

# draw the object
mesh = mesh.translate(-dist_vect).rot_x(np.pi/6).translate(dist_vect)
depth_buffer = np.zeros((HEIGHT, WIDTH), dtype=float)
screen.fill((0, 0, 0))
draw_object(screen, mesh, camera, depth_buffer)
pygame.display.flip()
pygame.image.save(screen, "screenshot.png")

# main loop
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

        # optionally draw here
        #mesh = mesh.translate(-dist_vect).rot_x(np.pi/6).translate(dist_vect)
        #depth_buffer = np.zeros((HEIGHT, WIDTH), dtype=float)
        #screen.fill((0, 0, 0))
        #draw_object(screen, mesh, camera, depth_buffer)
        #pygame.display.flip()
    time.sleep(0.2)
pygame.quit()
