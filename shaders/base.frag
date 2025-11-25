#version 450 core

in vec3 PointColor;

void main() {
    gl_FragColor = vec4(PointColor, 1.0);
}
