#version 450 core

layout(location = 0) in vec2 Point;
layout(location = 1) in int PointMembership;

out vec3 PointColor;

uniform vec3 clusterColors[20];
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

void main() {
    gl_Position = uProjection * uView * uModel * vec4(Point.x, Point.y + gl_VertexID, 0.0, 1.0);
    //gl_Position = vec4(Point, 0.0, 1.0);
    gl_PointSize = 5.0;
    PointColor = clusterColors[PointMembership];
    //PointColor = vec3(Point.x*0.5 + 0.5, Point.y*0.5 + 0.5, 0.0);
}
