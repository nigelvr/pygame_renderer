import sys
import time
import numpy as np
import pygame
from pprint import pprint

WIDTH, HEIGHT = 800, 600

focal_length = 600
center = (WIDTH/2,HEIGHT/2)

def object_coords_to_world_coords(vec3_vertices):
    return [
        (x - WIDTH / 2, y - HEIGHT / 2, 600)
        for x, y, _ in vec3_vertices
    ]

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

class Face:
    def __init__(self, vertices):
        self.vertices = vertices

    def apply_matrix(self, matrix):
        pivot = np.mean(self.vertices, axis=0)
        self.vertices = [
            matrix @ (np.array(v) - pivot) + pivot
            for v in self.vertices
        ]

    def normal(self):
        v0, v1, v2 = self.vertices[:3]
        edge1 = np.array(v1) - np.array(v0)
        edge2 = np.array(v2) - np.array(v0)
        normal = np.cross(edge1, edge2)
        norm = np.linalg.norm(normal)
        if norm == 0:
            return normal
        return normal / norm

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

class Obj:
    def __init__(self, v, n, t, f, name=None):
        self.v = np.asarray(v, dtype=float)
        self.n = np.asarray(n, dtype=float)
        self.t = np.asarray(t, dtype=float)
        self.f = f
        self.name = name

    @staticmethod
    def from_file(filename, name=None):
        v = []
        n = []
        t = []
        f = []
        with open(filename, 'r') as file:
            for line in file:
                if line.startswith('v '):
                    v.append(list(map(float, line.strip().split()[1:])))
                elif line.startswith('vn '):
                    n.append(list(map(float, line.strip().split()[1:])))
                elif line.startswith('vt '):
                    t.append(list(map(float, line.strip().split()[1:])))
                elif line.startswith('f '):
                    f.append([int(vert.split('/')[0]) for vert in line.strip().split()[1:]])
        return Obj(v, n, t, f, name=name)

    def to_string(self):
        lines = []
        if self.name is not None:
            lines.append("# " + self.name)
        for vert in self.v:
            lines.append('v ' + ' '.join(map(str, vert)))
        for norm in self.n:
            lines.append('vn ' + ' '.join(map(str, norm)))
        for tex in self.t:
            lines.append('vt ' + ' '.join(map(str, tex)))
        for face in self.f:
            # face_str = ' '.join(['/'.join(map(str, vert)) for vert in face])
            face_str = ' '.join(map(str, face))
            lines.append('f ' + face_str)
        return '\n'.join(lines)

    def to_file(self, filename):
        with open(filename, 'w') as file:
            file.write(self.to_string())

    def get_faces(self):
        faces = []
        for face in self.f:
            faces.append(Face([self.v[idx-1] for idx in face]))
        return faces

class Renderer:
    def __init__(self, camera):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Polygon Drawing")
        self.camera = camera

    def draw_2d_points(self, vec2_vertices, edge_thickness=2, color=(255, 0, 0)):
        pygame.draw.polygon(self.screen, color, vec2_vertices)
        pygame.draw.polygon(self.screen, (0, 0, 0), vec2_vertices, width=edge_thickness)

    def draw_face(self, face, edge_thickness=2):
        self.draw_faces([face], edge_thickness)

    def draw_faces(self, faces, edge_thickness=2):
        self.screen.fill((240, 240, 240))
        for face in sorted(faces, key=lambda face: np.mean([v[2] for v in face.vertices]), reverse=True):
            vec2_vertices = [self.camera.project(v) for v in face.vertices]
            normal = face.normal()
            color = tuple(int(c) for c in np.rint(np.clip((normal + 1) * 127.5, 0, 255)))
            self.draw_2d_points(vec2_vertices, edge_thickness, color=color)
        pygame.display.flip()

camera = Camera(focal_length, center)
renderer = Renderer(camera)
vec3_vertices = [
    (200, 100, 1),
    (500, 150, 1),
    (600, 400, 1),
    (350, 500, 1),
    (150, 300, 1)
]
vec3_vertices = object_coords_to_world_coords(vec3_vertices)
face = Face(vec3_vertices)


pivot = np.mean(vec3_vertices, axis=0)
angle = 0.0
clock = pygame.time.Clock()

if len(sys.argv) > 1:
    cube = Obj.from_file(sys.argv[1])
    cube.v = (cube.v - np.mean(cube.v, axis=0)) @ rot_x(0.35).T * 150 + [0, 0, 600]
    renderer.draw_faces(cube.get_faces(), edge_thickness=4)
else:
    renderer.draw_face(face, edge_thickness=4)

pygame.image.save(renderer.screen, "screenshot.png")

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
    
    time.sleep(0.2)

pygame.quit()
