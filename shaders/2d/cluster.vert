#version 450 core

layout(location = 0) in dvec2 Point;

out vec3 PointColor;

uniform vec3 clusterColors[20];
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

void main() {
    gl_Position = uProjection * uView * uModel * vec4(Point, 0.0, 1.0);
    gl_PointSize = 10.0;
    PointColor = clusterColors[gl_VertexID];
}
