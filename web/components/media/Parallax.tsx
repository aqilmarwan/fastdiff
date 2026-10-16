"use client";

/**
 * A still that leans toward the cursor (docs/frontend-rebuild-prompt.md, 17.10).
 *
 * The image's depth map (Depth Anything V2 Small, 18.4.4) displaces it in
 * WebGL2: near things move further than far things, at most 1.5% of the width,
 * eased by the `gentle` spring. A camera move, not new pixels -- the receipt
 * says "camera move added" wherever it is used (18.8).
 *
 * Desktop pointers only, and only once hovered: the canvas and both textures
 * are created on the first pointerenter, so a feed of parallax tiles costs
 * nothing until someone reaches for one. Touch, reduced motion, "Pause motion"
 * or no WebGL2: the poster, unmoved.
 */

import { useSpring } from "motion/react";
import { useEffect, useRef, useState } from "react";

import { mediaUrl, type MediaItem } from "@/lib/media";
import { spring } from "@/lib/motion";

import { useMotionPrefs } from "./motion-prefs";
import { Poster } from "./Poster";

const STRENGTH = 0.03; // uv shift at depth extremes: 0.5 * 0.03 = 1.5%

const VERTEX = `#version 300 es
in vec2 position;
out vec2 v;
void main() { v = vec2(position.x * 0.5 + 0.5, 0.5 - position.y * 0.5); gl_Position = vec4(position, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 v;
out vec4 color;
uniform sampler2D image;
uniform sampler2D depth;
uniform vec2 offset;
uniform float strength;
void main() {
  float d = texture(depth, v).r;
  vec2 uv = clamp(v - offset * (d - 0.5) * strength, 0.0, 1.0);
  color = texture(image, uv);
}`;

function load(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.decoding = "async";
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = src;
  });
}

type Scene = { draw: (x: number, y: number) => void };

async function createScene(canvas: HTMLCanvasElement, imageSrc: string, depthSrc: string): Promise<Scene | null> {
  const gl = canvas.getContext("webgl2", { premultipliedAlpha: true, antialias: false });
  if (!gl) return null;
  const [image, depth] = await Promise.all([load(imageSrc), load(depthSrc)]);

  const compile = (type: number, source: string) => {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    return shader;
  };
  const program = gl.createProgram()!;
  gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAGMENT));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);

  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, "position");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);

  const texture = (unit: number, source: HTMLImageElement, name: string) => {
    const handle = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, handle);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.uniform1i(gl.getUniformLocation(program, name), unit);
  };
  texture(0, image, "image");
  texture(1, depth, "depth");
  gl.uniform1f(gl.getUniformLocation(program, "strength"), STRENGTH);
  const uOffset = gl.getUniformLocation(program, "offset");

  const { width, height } = canvas.getBoundingClientRect();
  const density = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  gl.viewport(0, 0, canvas.width, canvas.height);

  return {
    draw(x, y) {
      gl.uniform2f(uOffset, x, y);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

type Props = { item: MediaItem; sizes: string; alt?: string; className?: string };

export function Parallax({ item, sizes, alt = "", className = "" }: Props) {
  const prefs = useMotionPrefs();
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const scene = useRef<Scene | null>(null);
  const [armed, setArmed] = useState(false);
  const [live, setLive] = useState(false);
  const x = useSpring(0, spring.gentle);
  const y = useSpring(0, spring.gentle);

  const enabled = Boolean(item.depthMap) && prefs.animate;

  useEffect(() => {
    if (!armed || !enabled || !canvas.current || !item.depthMap) return;
    let cancelled = false;
    const source = [...item.posters].filter((poster) => poster.width <= 1080).sort((a, b) => b.width - a.width)[0] ?? item.posters[0];
    createScene(canvas.current, mediaUrl(source.path), mediaUrl(item.depthMap.path))
      .then((created) => {
        // A cancelled run leaves the context alive: the canvas may be reused by
        // the next run, and a lost context cannot be recovered.
        if (cancelled || !created) return;
        scene.current = created;
        created.draw(x.get(), y.get());
        setLive(true);
      })
      .catch(() => {});
    const redraw = () => scene.current?.draw(x.get(), y.get());
    const unsubscribe = [x.on("change", redraw), y.on("change", redraw)];
    return () => {
      cancelled = true;
      unsubscribe.forEach((stop) => stop());
      scene.current = null;
      setLive(false);
    };
  }, [armed, enabled, item, x, y]);

  const finePointer = () => matchMedia("(hover: hover) and (pointer: fine)").matches;

  return (
    <div
      ref={box}
      className={`relative overflow-hidden ${className}`}
      style={{ aspectRatio: `${item.width} / ${item.height}` }}
      onPointerEnter={() => enabled && finePointer() && setArmed(true)}
      onPointerMove={(event) => {
        if (!live) return;
        const rect = box.current!.getBoundingClientRect();
        x.set(((event.clientX - rect.left) / rect.width - 0.5) * 2);
        y.set(((event.clientY - rect.top) / rect.height - 0.5) * 2);
      }}
      onPointerLeave={() => {
        x.set(0);
        y.set(0);
      }}
    >
      <Poster item={item} sizes={sizes} alt={alt} />
      {armed && enabled ? (
        <canvas
          ref={canvas}
          aria-hidden
          className={`pointer-events-none absolute inset-0 size-full transition-opacity duration-(--duration-fast) ${live ? "opacity-100" : "opacity-0"}`}
        />
      ) : null}
    </div>
  );
}
