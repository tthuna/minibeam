//! Shaders WGSL. Les structures doivent rester d'accord avec celles de render.rs.

const COMMON: &str = r#"
fn display(c: vec3f) -> vec3f { return pow((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(1.0 / 2.2)); }
// Inverse exact de display()
fn undisplay(c: vec3f) -> vec3f {
    let y = pow(clamp(c, vec3f(0.0), vec3f(1.009)), vec3f(2.2));
    let a = 2.51 - 2.43 * y;
    let b = 0.03 - 0.59 * y;
    return (sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a);
}
"#;

/// Vue en cours, ombres, ciel et éclairage : commun à tout ce qui est en 3D.
const LIGHTING: &str = r#"
struct View {
    camera: mat4x4f,
    rays: mat4x4f,               // d'un coin d'écran à sa direction de vue
    light: mat4x4f,
    eye: vec4f,                  // xyz
    sun: vec4f,                  // direction, w : 1 dans le garage
    night: vec4f,                // x : 1 la nuit, y : nombre de voitures dans lamps
    // Par voiture : milieu des deux phares et demi-écart ; direction (longueur = éclat) et éclat des feux arrière
    lamps: array<vec4f, 16>,
    rest: array<vec4f, 40>,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var shadowmap: texture_depth_2d;
@group(0) @binding(2) var envmap: texture_2d<f32>;
@group(0) @binding(3) var tiled: sampler;
@group(0) @binding(4) var nearer: sampler_comparison;

struct Vertex {
    @location(0) pos: vec3f,
    @location(1) uv: vec2f,
    @location(2) normal: vec4f,
    @location(3) color: vec4f,
}

fn linear(c: vec3f) -> vec3f { return pow(c, vec3f(2.2)); }
fn envRaw(d: vec3f, lod: f32) -> vec3f {
    let uv = vec2f(atan2(d.z, d.x) / 6.2831853 + 0.5, acos(clamp(d.y, -1.0, 1.0)) / 3.1415927);
    let c = textureSampleLevel(envmap, tiled, uv, lod).rgb;
    if (view.night.x < 0.5) { return c; }
    // Nuit tirée du ciel de jour : bleu sombre, nuages gris
    let light = dot(c, vec3f(0.3, 0.5, 0.2));
    let cloud = clamp((c.r / max(c.b, 0.01) - 0.55) * 2.2, 0.0, 1.0);
    return mix(vec3f(0.030, 0.043, 0.085), vec3f(0.135, 0.155, 0.205), cloud * light * light);
}
fn env(d: vec3f, lod: f32) -> vec3f {
    var c = linear(envRaw(d, lod));
    // Le panorama est en 8 bits : on redonne de l'énergie aux hautes lumières
    c *= 1.0 + 2.0 * smoothstep(0.6, 1.0, max(c.r, max(c.g, c.b)));
    if (view.sun.w > 0.5) { return c; }
    // Hors du garage, le bas du panorama est une brume : on y met le sol
    return mix(vec3f(0.075, 0.085, 0.05) * (1.0 - 0.93 * view.night.x), c, smoothstep(-0.06, 0.03, d.y));
}
fn shadow(world: vec3f, n: vec3f) -> f32 {
    let side = f32(textureDimensions(shadowmap).x);
    let q = (view.light * vec4f(world + n * max(0.05, 150.0 / side), 1.0)).xyz;
    let p = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) { return 1.0; }
    var lit = 0.0;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            lit += textureSampleCompareLevel(shadowmap, nearer, p + vec2f(f32(x), f32(y)) / side * 1.2, q.z - 0.0003);
        }
    }
    let edge = 1.0 - smoothstep(vec2f(0.42), vec2f(0.5), abs(p - 0.5));
    return mix(1.0, lit / 9.0, edge.x * edge.y);
}
// Phares et feux arrière de toutes les voitures, pour une surface de normale n
fn beams(world: vec3f, n: vec3f) -> vec3f {
    var total = vec3f(0.0);
    for (var i = 0; i < i32(view.night.y); i++) {
        let a = view.lamps[i * 2];
        let b = view.lamps[i * 2 + 1];
        if (distance(world, a.xyz) > 160.0) { continue; }
        let power = length(b.xyz);
        let dir = b.xyz / max(power, 1e-4);
        let side = normalize(vec3f(dir.z, 0.0, -dir.x));
        let up = cross(dir, side);
        if (power > 0.02) {
            for (var s = -1.0; s < 2.0; s += 2.0) {
                let d = world - a.xyz - side * a.w * s;
                let far = length(d);
                let l = d / far;
                let ahead = dot(l, dir);
                if (ahead < 0.2) { continue; }
                let wide = dot(l, side) / ahead - s * 0.03;
                let high = dot(l, up) / ahead;
                // Feux de croisement : tache vive sous la coupure, large nappe devant, peu de lumière au-dessus
                let spot = exp(-wide * wide * 22.0) * (0.10 + 0.90 * (1.0 - smoothstep(-0.015, 0.045, high)));
                let fill = 0.35 * exp(-wide * wide * 2.6) * (1.0 - smoothstep(-0.08, 0.10, high));
                let facing = smoothstep(-0.02, 0.10, -dot(n, l)) * (0.55 - 0.45 * dot(n, l));
                total += vec3f(1.0, 0.91, 0.74) * power * (spot + fill) * facing * 6.0 / (1.0 + far * far / 1500.0);
            }
        }
        if (b.w > 0.0) {
            // Lueur rouge derrière la voiture ; pour feux seuls (stop), la direction est donnée sans éclat
            let d = world - (a.xyz - dir * 4.25);
            let far = dot(d, d);
            if (power > 0.0 && far < 60.0) {
                total += vec3f(1.0, 0.035, 0.02) * b.w * max(0.15 - dot(n, normalize(d)), 0.0) * (1.0 - smoothstep(-0.5, 0.3, dot(d, dir))) / (0.6 + far);
            }
        }
    }
    return total;
}
fn sunColor() -> vec3f {
    if (view.night.x > 0.5) { return vec3f(0.17, 0.21, 0.31); }
    return select(vec3f(3.1, 2.8, 2.4), vec3f(1.25, 1.22, 1.16), view.sun.w > 0.5);
}
fn ambient(n: vec3f) -> vec3f {
    if (view.sun.w > 0.5) { return env(n, 6.0) * 1.5 + 0.10; }
    if (view.night.x > 0.5) { return vec3f(0.055, 0.070, 0.115) * (0.65 + 0.35 * n.y); }
    let sky = env(normalize(vec3f(n.x, abs(n.y) + 0.25, n.z)), 7.0) * 1.25;
    return mix(vec3f(0.13, 0.135, 0.09), sky, n.y * 0.5 + 0.5);
}
// Mise en image : ACES puis gamma, et brume atmosphérique vers l'horizon.
// Non bornée à 1 : le post-traitement y retrouve l'intensité des hautes lumières.
fn finish(light: vec3f, world: vec3f) -> vec3f {
    let c = display(max(light, vec3f(0.0)) * 0.82);
    if (view.sun.w > 0.5) { return c; }
    let d = world - view.eye.xyz;
    let dist = length(d);
    let haze = envRaw(normalize(vec3f(d.x, dist * 0.04, d.z)), 7.0);
    return mix(c, haze, 1.0 - exp(-pow(dist / 1500.0, 1.4)));
}
"#;

/// Objets et terrain : placement des sommets, déformation des voitures comprise.
const SOLID: &str = r#"
struct Object {
    mvp: mat4x4f,
    model: mat4x4f,
    opts: vec4f,                 // x : déformation active, y : frein, z : peinture réaliste, w : éclat des phares
    paint: vec4f,                // couleur, w : 1 pour une carrosserie
    hinge: vec4f,                // phares escamotables : charnière (y, z), angle, w : 1 pour percer la carrosserie
    hole: vec4f,                 // logement des phares escamotables : z puis |x|, minimum et maximum
    pivot: vec4f,                // pièce mobile : point fixe, puis angle
    axis: vec4f,                 // son axe ; w : 1 vu de l'habitacle, 2 pour la glace du rétroviseur
    delta: array<vec4f, 40>,
}
@group(1) @binding(0) var<uniform> object: Object;

struct Solid {
    @builtin(position) at: vec4f,
    @location(0) world: vec3f,
    @location(1) bent: vec3f,
    @location(2) local: vec3f,
    // centroid : sans lui, le MSAA extrapole hors des facettes fines et sème des points blancs
    @location(3) @interpolate(perspective, centroid) normal: vec3f,
    @location(4) @interpolate(perspective, centroid) uv: vec2f,
    @location(5) color: vec4f,   // couleur, puis identifiant de matière
    @location(6) dark: f32,      // ombre des creux, calculée par build_cars.py
}

@vertex fn solid(v: Vertex) -> Solid { return laid(v, object.opts.x > 0.5); }

// `caged` : la tôle suit l'ossature de 40 nœuds
fn laid(v: Vertex, caged: bool) -> Solid {
    let raw = v.normal * 255.0;
    var p = v.pos;
    var n = (raw.xyz - 128.0) / 127.0;
    if (object.hinge.z != 0.0 && raw.w > 254.5) {
        // Comme turn() dans lamps.rs
        let s = sin(object.hinge.z);
        let c = cos(object.hinge.z);
        let q = p.yz - object.hinge.xy;
        p = vec3f(p.x, object.hinge.xy + vec2f(q.x * c + q.y * s, q.y * c - q.x * s));
        n = vec3f(n.x, n.y * c + n.z * s, n.z * c - n.y * s);
    }
    if (object.pivot.w != 0.0) {
        let s = sin(object.pivot.w);
        let c = cos(object.pivot.w);
        let k = object.axis.xyz;
        let q = p - object.pivot.xyz;
        p = object.pivot.xyz + q * c + cross(k, q) * s + k * dot(k, q) * (1.0 - c);
        n = n * c + cross(k, n) * s + k * dot(k, n) * (1.0 - c);
    }
    let local = p;
    if (caged) {
        // Chaque sommet suit les nœuds physiques les plus proches
        var sum = vec3f(0.0);
        var total = 0.0;
        for (var i = 0; i < 40; i++) {
            let q = local - view.rest[i].xyz;
            let near = 1.0 / (dot(q, q) + 0.015);
            sum += object.delta[i].xyz * near * near;
            total += near * near;
        }
        p += sum / total;
    }
    return Solid(object.mvp * vec4f(p, 1.0), (object.model * vec4f(p, 1.0)).xyz, p, local, (object.model * vec4f(n, 0.0)).xyz, v.uv, vec4f(v.color.rgb, v.color.a * 255.0), select(raw.w / 240.0, 0.0, raw.w > 254.5));
}
"#;

const OBJECT: &str = r#"
@group(3) @binding(0) var<uniform> nodes: array<vec4f, 256>;

// Voiture simulée : chaque sommet suit les huit nœuds de sa pièce choisis par panels.rs
@vertex fn supple(v: Vertex, @location(4) near: vec4u, @location(5) far: vec4u, @location(6) strong: vec4f, @location(7) weak: vec4f) -> Solid {
    var out = laid(v, false);
    var p = out.local;
    for (var k = 0; k < 4; k++) {
        p += nodes[near[k]].xyz * strong[k] + nodes[far[k]].xyz * weak[k];
    }
    out.at = object.mvp * vec4f(p, 1.0);
    out.world = (object.model * vec4f(p, 1.0)).xyz;
    out.bent = p;
    return out;
}

@group(2) @binding(0) var tex: texture_2d<f32>;

// Trous : feuillage, et carrosserie au-dessus des phares escamotables sortis
fn hollow(v: Solid, alpha: f32) -> bool {
    let m = i32(v.color.a + 0.5);
    let open = object.hinge.w > 0.5 && m == 1 && v.local.z > object.hole.x && v.local.z < object.hole.y && abs(v.local.x) > object.hole.z
        && abs(v.local.x) < object.hole.w && v.local.y > object.hinge.x - 0.2;
    return m == 5 && alpha < 0.4 || open;
}

@fragment fn silhouette(v: Solid) {
    if (hollow(v, textureSample(tex, tiled, v.uv).a)) { discard; }
}

@fragment fn surface(v: Solid) -> @location(0) vec4f {
    let t = textureSample(tex, tiled, v.uv);
    let m = i32(v.color.a + 0.5);
    // Facettes intacte et déformée ; l'image descend quand y augmente, d'où l'ordre des produits
    let a = cross(dpdy(v.local), dpdx(v.local));
    let b = cross(dpdy(v.bent), dpdx(v.bent));
    if (hollow(v, t.a)) { discard; }
    if (object.axis.w > 1.5) { return vec4f(t.rgb * 0.92, 1.0 / v.at.w); }

    let toEye = normalize(view.eye.xyz - v.world);
    var n = normalize(v.normal);
    if (object.opts.x > 0.5 && dot(a, a) > 1e-20 && dot(b, b) > 1e-20) {
        // Normale corrigée par l'écart entre les deux facettes, en repère local :
        // loin de l'origine, les dérivées en repère monde sont trop bruitées
        n = normalize(n + (object.model * vec4f(normalize(b) - normalize(a), 0.0)).xyz * 0.9);
    }
    // Dos de la tôle, vu de l'habitacle : garniture sombre
    let lining = object.axis.w > 0.5 && (m == 1 || m == 11) && dot(n, toEye) < 0.0;
    if (m != 5 && dot(n, toEye) < 0.0) { n = -n; }

    let paint = object.paint;
    var albedo = linear(t.rgb) * v.color.rgb;
    var f0 = vec3f(0.04);
    var rough = 0.9;
    var mirror = 0.0;
    var ao = 1.0;
    var glow = vec3f(0.0);
    if (m == 1) {
        // Alpha de la texture : 1 peinture, 0.5 vitre, 0.25 optique, 0 plastique
        let lacquer = smoothstep(0.5, 0.62, t.a) * t.a;
        // Le bord des joints mélange blanc et noir : on retire la part de blanc
        albedo = max(linear(t.rgb) - lacquer * (1.0 - paint.rgb), vec3f(0.0));
        // Transition progressive : un seuil net dessinerait des marches au bord des joints
        let gloss = smoothstep(0.05, 0.20, t.a);
        let lamp = t.a > 0.15 && t.a < 0.35;
        rough = mix(0.7, 0.04, gloss);
        mirror = gloss;
        let glass = smoothstep(0.36, 0.46, t.a) * (1.0 - smoothstep(0.54, 0.64, t.a));
        f0 = mix(f0, vec3f(0.08), glass);
        albedo *= 1.0 - 0.5 * glass;
        if (lamp && t.r > 0.45 && t.g < 0.2 && v.local.z < -1.8) {
            glow = vec3f(1.0, 0.03, 0.02) * select(mix(0.12, 0.75, object.opts.w), 3.0, object.opts.y > 0.5);
        }
        if (lamp && v.local.z > 1.7 && v.local.y > 0.16 && abs(v.local.x) > 0.3 && t.r - t.b < 0.1) {
            glow = vec3f(1.0, 0.95, 0.82) * smoothstep(0.55, 0.92, t.b) * mix(0.10, 3.2, object.opts.w);
        }
    } else if (m == 2) { f0 = max(albedo, vec3f(0.1)); albedo *= 0.35; rough = 0.35; mirror = 1.0; }
    else if (m == 3) { rough = 0.85; }
    else if (m == 4) {
        glow = v.color.rgb * linear(t.rgb) * 2.6;
        // Optique en relief d'une voiture : du verre, tant que les phares sont éteints
        if (paint.a > 0.5) {
            // Clignotants des voitures refaites, orange ou sous les phares : ils ne s'allument pas avec eux
            let idle = object.opts.z > 0.5 && (v.color.r - v.color.b > 0.3 || v.local.z > 1.5 && v.local.y < 0.14);
            glow *= mix(0.05, 1.5 * v.color.r, select(object.opts.w, 0.0, idle)); albedo *= 0.55; f0 = vec3f(0.10); rough = 0.06; mirror = 1.0; }
    }
    else if (m == 8) {
        if (object.opts.z > 0.5) { albedo *= 0.35; }    // en relief : la glace rouge posée devant ajoute déjà son éclat
        let third = abs(v.color.r - 0.5) < 0.02;        // troisième feu stop : au freinage seulement
        glow = vec3f(1.0, 0.03, 0.02) * select(select(mix(0.1, 0.8, object.opts.w), 0.1, third), 4.0, object.opts.y > 0.5);
    }
    else if (m == 9) { f0 = albedo; albedo *= 0.1; rough = 0.08; mirror = 1.0; }
    else if (m == 10) { rough = 0.5; mirror = 0.25; }
    else if (m == 11) { albedo = paint.rgb; rough = 0.04; mirror = 1.0; }
    else if (m == 12) { rough = 0.22; mirror = 0.9; }
    else if (m == 16) {
        rough = 0.06; mirror = 1.0; f0 = vec3f(0.06); albedo *= 0.7;
        glow = albedo * 0.10;
    }
    else if (m == 17) { rough = 0.8; glow = albedo * mix(1.7, 0.75, object.opts.w); }    // cadrans, éclairés avec les phares
    if (lining) { albedo = vec3f(0.02); f0 = vec3f(0.04); rough = 0.9; mirror = 0.0; glow = vec3f(0.0); }
    // Réflecteur de phare fixe : il renvoie l'éclat de l'ampoule quand les phares sont allumés
    if (object.opts.z > 0.5 && object.hinge.w < 0.5 && (m == 9 || m == 16) && v.local.z > 1.6 && v.local.y > 0.16 && abs(v.local.x) > 0.3 && v.color.r - v.color.b < 0.1) {
        glow += v.color.rgb * vec3f(1.0, 0.95, 0.82) * 1.6 * object.opts.w;
    }
    // Voiture : le dessous et les passages de roue reçoivent peu de ciel
    if (paint.a > 0.5) { ao = mix(0.35, 1.0, smoothstep(-0.36, 0.25, v.local.y)); }
    ao *= 1.0 - v.dark;
    let varnish = object.opts.z > 0.5 && !lining && (m == 11 || m == 1 && t.a > 0.9);

    let leaves = m == 5;
    let sun = view.sun.xyz;
    var lit = 1.0;
    var ndl = max(dot(n, sun), 0.0);
    if (leaves) { albedo *= 0.55; ndl = 0.35 + 0.65 * max(dot(n, sun) * 0.6 + 0.4, 0.0); } else { lit = shadow(v.world, n); }
    var c = albedo * (sunColor() * ndl * lit + ambient(n) * ao + beams(v.world, select(n, normalize(toEye + n * 0.3), leaves)));

    let h = normalize(toEye + sun);
    let nv = max(dot(n, toEye), 0.0);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0) * (1.0 - rough * 0.8);
    let power = mix(900.0, 12.0, sqrt(rough));
    // Les picots d'une optique renverraient chacun le soleil : elle paraîtrait allumée
    let spark = select(1.0, 0.08, m == 16);
    if (!leaves) { c += spark * sunColor() * lit * ndl * fresnel * pow(max(dot(n, h), 0.0), power) * (power + 8.0) / 26.0; }
    if (varnish) {
        // Paillettes sous le vernis : large halo de la couleur de la peinture, et ciel flou renvoyé par la base
        let base = albedo * 0.55 + 0.012;
        c += sunColor() * lit * ndl * base * pow(max(dot(n, h), 0.0), 26.0) * 1.3;
        c += env(reflect(-toEye, n), 5.5) * base * (0.35 + 0.65 * nv) * ao * 0.45;
    }
    if (mirror > 0.0) { c += env(reflect(-toEye, n), 0.5 + rough * 8.0) * fresnel * mirror * mix(0.5, 1.0, ao); }
    return vec4f(finish(c + glow, v.world), 1.0 / v.at.w); // alpha : profondeur en mètres
}

// Pièces transparentes des voitures, posées sur l'image déjà dessinée ; alpha : part de l'image cachée
@fragment fn glazing(v: Solid) -> @location(0) vec4f {
    let toEye = normalize(view.eye.xyz - v.world);
    var n = normalize(v.normal);
    let a = cross(dpdy(v.local), dpdx(v.local));
    let b = cross(dpdy(v.bent), dpdx(v.bent));
    if (dot(a, a) > 1e-20 && dot(b, b) > 1e-20) { n = normalize(n + (object.model * vec4f(normalize(b) - normalize(a), 0.0)).xyz * 0.9); }
    let inside = dot(n, toEye) < 0.0;
    if (inside) { n = -n; }
    let tint = v.color.rgb;
    let vivid = max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b));
    // Vitre teintée, ou verre d'optique : incolore il montre le réflecteur, coloré il le voile
    var veil = select(0.05 + 0.75 * vivid, 0.36, i32(v.color.a + 0.5) == 13);
    var fresnel = 0.05 + 0.95 * pow(1.0 - max(dot(n, toEye), 0.0), 5.0);
    // De l'intérieur, l'œil habitué à l'ombre voit clair à travers la vitre
    if (object.axis.w > 0.5) { veil *= 0.12; fresnel *= 0.35; }
    let h = normalize(toEye + view.sun.xyz);
    let lit = shadow(v.world, n);
    var c = env(reflect(-toEye, n), 0.5) * fresnel * select(1.0, 0.25, inside) * (1.0 - v.dark);
    c += sunColor() * lit * max(dot(n, view.sun.xyz), 0.0) * fresnel * pow(max(dot(n, h), 0.0), 700.0) * 27.0;
    c += tint * veil * (ambient(n) + sunColor() * lit * 0.3);
    let hidden = 1.0 - (1.0 - veil) * (1.0 - fresnel);
    return vec4f(finish(c, v.world), hidden);
}
"#;

const TERRAIN: &str = r#"
struct Ground {
    opts: vec4f,                 // y : cartes en tuiles, z : écart des places de la grille
    map: vec4f,                  // demi-étendues x et z, abscisse du départ, w : 1 au col de montagne, 2 sur autoroute
    cars: array<vec4f, 16>,      // position et cap de chaque voiture : occlusion au sol
}
@group(2) @binding(0) var<uniform> ground: Ground;
@group(2) @binding(1) var surfacemap: texture_2d<f32>;
@group(2) @binding(2) var alongmap: texture_2d<f32>;
@group(2) @binding(3) var tilemap: texture_2d<f32>;
@group(2) @binding(4) var asphaltTex: texture_2d<f32>;
@group(2) @binding(5) var asphaltNormal: texture_2d<f32>;
@group(2) @binding(6) var grassTex: texture_2d<f32>;
@group(2) @binding(7) var grassNormal: texture_2d<f32>;
@group(2) @binding(8) var gravelTex: texture_2d<f32>;
@group(2) @binding(9) var gravelNormal: texture_2d<f32>;

// Pixel du circuit vers pixel des cartes ; en tuiles, comme Tiles::pixel dans track.rs
fn place(at: vec2i) -> vec2i {
    if (ground.opts.y < 0.5) { return clamp(at, vec2i(0), vec2i(textureDimensions(surfacemap)) - 1); }
    let p = clamp(at, vec2i(0), vec2i(ground.map.xy * 2.0) - 1);
    let t = textureLoad(tilemap, p / 64, 0);
    let tile = i32(t.r * 255.0 + 0.5) * 256 + i32(t.g * 255.0 + 0.5);
    return vec2i(tile % 64, tile / 64) * 64 + p % 64;
}
// Interpolation à la main : les distances sont codées sur deux octets
fn surfaceAt(p: vec2i) -> vec4f {
    let s = textureLoad(surfacemap, place(p), 0);
    return vec4f((s.r * 65280.0 + s.g * 255.0) / 65535.0 * 128.0 - 64.0, (s.ba * 2.0 - 1.0) * 8.0, 0.0);
}
fn alongAt(p: vec2i) -> vec4f {
    let s = textureLoad(alongmap, place(p), 0);
    if (ground.opts.y > 0.5) {
        // Abscisse sur 23 bits, en 1/256 m ; le bit de tête du troisième octet marque les vibreurs
        let low = floor(s.b * 255.0 + 0.5);
        let kerb = step(128.0, low);
        return vec4f((floor(s.r * 255.0 + 0.5) * 256.0 + floor(s.g * 255.0 + 0.5)) * 0.5 + (low - 128.0 * kerb) / 256.0, kerb, (s.a * 2.0 - 1.0) * 12.0, 0.0);
    }
    return vec4f((s.r * 65280.0 + s.g * 255.0) / 65535.0 * 8192.0, s.b, (s.a * 2.0 - 1.0) * 12.0, 0.0);
}
fn blend(a: vec4f, b: vec4f, c: vec4f, d: vec4f, f: vec2f) -> vec4f { return mix(mix(a, b, f.x), mix(c, d, f.x), f.y); }
fn surfaceNear(q: vec2f) -> vec4f {
    let p = vec2i(floor(q));
    return blend(surfaceAt(p), surfaceAt(p + vec2i(1, 0)), surfaceAt(p + vec2i(0, 1)), surfaceAt(p + vec2i(1, 1)), fract(q));
}
fn alongNear(q: vec2f) -> vec4f {
    let p = vec2i(floor(q));
    return blend(alongAt(p), alongAt(p + vec2i(1, 0)), alongAt(p + vec2i(0, 1)), alongAt(p + vec2i(1, 1)), fract(q));
}
// Lecture permise sous condition : les dérivées, qui n'y existent pas, sont données
fn sampled(t: texture_2d<f32>, at: vec2f, scale: f32, dx: vec2f, dy: vec2f) -> vec4f { return textureSampleGrad(t, tiled, at / scale, dx / scale, dy / scale); }
fn band(x: f32, a: f32, b: f32, w: f32) -> f32 { return smoothstep(a - w, a + w, x) * (1.0 - smoothstep(b - w, b + w, x)); }
// Reste toujours positif, même pour un nombre négatif
fn wrap(x: f32, m: f32) -> f32 { return x - m * floor(x / m); }

@fragment fn terrain(v: Solid) -> @location(0) vec4f {
    let world = v.world;
    let map = ground.map;
    let xz = world.xz;
    let montane = select(0.0, 1.0, map.w == 1.0);
    let motorway = select(0.0, 1.0, map.w == 2.0);
    var n = normalize(v.normal);
    let dx = dpdx(xz);
    let dy = dpdy(xz);
    let away = length(view.eye.xyz - world);
    let px = max(away * 0.0012, 0.01);
    let near = exp(-away / 70.0);
    let relief = near > 0.01;                         // au-delà de 320 m, le grain du sol ne se voit plus
    let inside = abs(xz.x) < map.x && abs(xz.y) < map.y;
    let g1 = textureSample(grassTex, tiled, xz / 2.3).rgb;

    // Nature du sol d'abord : seuls les matériaux présents sont ensuite calculés
    var s = vec4f(64.0, 8.0, 8.0, 0.0);
    let q = xz + map.xy - 0.5;
    if (inside) {
        s = surfaceAt(vec2i(floor(q)));
        // Loin de tout bord, les quatre pixels voisins donneraient le même sol
        if (s.x < max(px, 3.0) + 3.0 || min(s.y, s.z) < 3.0) { s = surfaceNear(q); }
    }
    let ragged = (g1.g - 0.35) * 0.5;                 // bord irrégulier des matériaux
    let gravel = 1.0 - smoothstep(-0.15, 0.15, s.z + ragged);
    let road = 1.0 - smoothstep(-0.12, 0.12, s.y + ragged * 0.5);
    let course = 1.0 - smoothstep(-px, px, s.x);
    var hard = max(road, course);
    let bare = montane * (1.0 - smoothstep(0.80, 0.90, n.y + (g1.g - 0.35) * 0.12));

    let grain = sampled(grassTex, xz, 37.0, dx, dy).g; // variations à grande échelle
    var albedo = vec3f(0.0);
    var bump = vec3f(0.5, 0.5, 1.0);
    var gravelC = vec3f(0.0);
    var gravelN = bump;
    var tarC = vec3f(0.0);
    var blotch = 0.0;
    var bumpiness = 0.9;
    var gloss = 0.0;
    if (hard < 1.0 && gravel < 1.0) {
        // Herbe : deux échelles mêlées pour casser la répétition
        let g2 = sampled(grassTex, xz.yx, 9.1, dx.yx, dy.yx).rgb;
        let lum = dot(mix(g1, g2, 0.4), vec3f(0.35, 0.5, 0.15));
        albedo = mix(vec3f(0.012, 0.030, 0.006), vec3f(0.085, 0.125, 0.030), smoothstep(0.2, 0.75, lum));
        albedo *= 0.75 + 0.75 * grain;
        albedo = mix(albedo, albedo * vec3f(1.35, 1.12, 0.8), smoothstep(0.5, 0.75, sampled(grassTex, xz, 143.0, dx, dy).r));
        if (relief) { bump = sampled(grassNormal, xz, 2.3, dx, dy).xyz; }
    }
    if (hard < 1.0 && max(gravel, bare) > 0.0) {
        gravelC = linear(sampled(gravelTex, xz, 2.0, dx, dy).rgb);
        if (relief) { gravelN = sampled(gravelNormal, xz, 2.0, dx, dy).xyz; }
    }
    // Au col : sous-bois plus sombre, et terre à nu dans les pentes raides
    albedo *= mix(1.0, 0.72, montane);
    albedo = mix(albedo, gravelC * vec3f(0.26, 0.20, 0.14), bare);
    bump = mix(bump, gravelN, bare);

    if (inside) {
        albedo = mix(albedo, gravelC * vec3f(0.55, 0.48, 0.38) * (0.75 + 0.5 * grain), gravel);
        bump = mix(bump, gravelN, gravel);

        if (hard > 0.0 || s.x < 3.0) {
            blotch = sampled(grassTex, xz, 61.0, dx, dy).g;
            tarC = linear(sampled(asphaltTex, xz, 2.7, dx, dy).rgb);
        }
        var tar = vec3f(dot(tarC, vec3f(0.33))) * vec3f(1.0, 1.0, 1.03);
        tar = (0.042 + tar * 3.0) * (0.5 + 0.95 * blotch);
        albedo = mix(albedo, tar * 1.25, road);

        if (s.x < 3.0) {
            let a = alongNear(q);
            // Gomme déposée sur la trajectoire
            let streaks = textureSampleLevel(grassTex, tiled, vec2f(a.z / 7.0, a.x / 160.0), 2.0).g;
            var racing = tar * mix(1.0, 0.35 + 0.7 * streaks, (1.0 - motorway) * (1.0 - smoothstep(1.2, 4.6, abs(a.z))));
            var white = (1.0 - motorway) * band(s.x, -0.27, -0.12, px);
            // Ligne de départ en damier, puis cases de la grille
            let d = a.x - map.z;
            let check = wrap(floor(d / 0.4) + floor(a.z / 0.4), 2.0);
            racing = mix(racing, vec3f(check * 0.6 + 0.015), band(d, -0.6, 0.6, px));
            for (var k = 0; k < 8; k++) {
                let slot = d + 5.6 + f32(k) * 9.0;
                let lat = a.z - select(-1.0, 1.0, k % 2 == 0) * ground.opts.z;
                white = max(white, band(slot, -0.1, 0.1, px) * band(lat, -1.2, 1.2, px));
                white = max(white, band(slot, -0.9, 0.0, px) * max(band(lat, -1.2, -1.05, px), band(lat, 1.05, 1.2, px)));
            }
            racing = mix(racing, vec3f(0.62) * (0.75 + 0.5 * blotch), white * 0.9);
            // Ligne centrale jaune de la route de montagne, interrompue sur la grille
            let middle = montane * band(a.z, -0.07, 0.07, px) * smoothstep(1.0, 2.0, d);
            racing = mix(racing, vec3f(0.60, 0.33, 0.03) * (0.75 + 0.5 * blotch), middle * 0.9);
            if (motorway > 0.5) {
                // Chaussée claire, bords continus et trois lignes de voies : 6 m peints, 12 m de vide
                let lane = band(wrap(a.x, 18.0), 0.0, 6.0, px);
                var lines = max(band(a.z, 8.45, 8.70, px), band(a.z, -6.75, -6.45, px));
                for (var k = 0; k < 3; k++) {
                    let c = 4.82 - 3.75 * f32(k);
                    lines = max(lines, band(a.z, c - 0.08, c + 0.08, px) * lane);
                }
                let joint = band(wrap(a.z + 6.6, 3.75), 0.28, 0.32, px * 0.5);
                racing = mix(racing * 1.35, vec3f(0.66) * (0.8 + 0.4 * blotch), lines * 0.92) * (1.0 - 0.25 * joint);
            }
            albedo = mix(albedo, racing, course);
            gloss = course;
            // Vibreurs rouges et blancs
            let kerb = band(s.x, 0.0, 1.1, px) * smoothstep(0.45, 0.55, a.y);
            let stripe = smoothstep(-0.1, 0.1, sin(a.x * 3.14159 / 1.2));
            let kerbC = mix(vec3f(0.50, 0.025, 0.02), vec3f(0.62), stripe) * (0.8 + tarC.g * 8.0);
            albedo = mix(albedo, kerbC, kerb);
            n = normalize(n + vec3f(sin((xz.x + xz.y) * 10.5) * 0.12 * kerb, 0.0, 0.0));
            hard = max(hard, kerb);
        }
        if (relief && hard > 0.0) { bump = mix(bump, sampled(asphaltNormal, xz, 2.7, dx, dy).xyz, hard); }
        bumpiness = mix(bumpiness, 0.5, hard);
    }
    bump = (bump * 2.0 - 1.0) * bumpiness * select(0.0, near, relief);
    n = normalize(n + vec3f(bump.x, 0.0, -bump.y));

    var ao = 1.0;
    for (var i = 0; i < 8; i++) {
        let car = ground.cars[i * 2];
        if (car.w < 0.5) { continue; }
        let d = world - car.xyz;
        let f = ground.cars[i * 2 + 1].xy;
        let p = abs(vec2f(dot(d.xz, vec2f(f.y, -f.x)), dot(d.xz, f))) - vec2f(0.70, 1.95);
        let gap = length(max(p, vec2f(0.0))) + min(max(p.x, p.y), 0.0) + max(-d.y - 0.75, 0.0);
        ao = min(ao, mix(0.25, 1.0, smoothstep(-0.35, 0.65, gap)));
    }
    let lit = shadow(world, n);
    let ndl = max(dot(n, view.sun.xyz), 0.0);
    var c = albedo * ((sunColor() * ndl * lit + ambient(n)) * ao + beams(world, n));
    // Reflet rasant de l'enrobé face au soleil
    let toEye = normalize(view.eye.xyz - world);
    let fres = pow(1.0 - max(dot(n, toEye), 0.0), 5.0);
    c += sunColor() * lit * gloss * (0.03 + 0.25 * fres) * pow(max(dot(n, normalize(toEye + view.sun.xyz)), 0.0), 24.0);
    if (gloss > 0.0) { c += env(reflect(-toEye, n), 6.0) * fres * 0.25 * gloss * ao; }
    return vec4f(finish(c, world), 1.0 / v.at.w);
}
"#;

const SKY: &str = r#"
struct Dome { @builtin(position) at: vec4f, @location(0) dir: vec3f }
@vertex fn dome(@builtin(vertex_index) i: u32) -> Dome {
    let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return Dome(vec4f(p, 1.0, 1.0), (view.rays * vec4f(p, 1.0, 0.0)).xyz);
}
@fragment fn sky(v: Dome) -> @location(0) vec4f {
    let d = normalize(v.dir);
    let haze = envRaw(normalize(vec3f(d.x, 0.04, d.z)), 7.0);
    var c = mix(haze, envRaw(d, 0.0), smoothstep(0.0, 0.12, d.y));
    if (view.night.x > 0.5) {
        // Étoiles : une au plus par case d'une grille posée sur la sphère, cachées par les nuages
        let up = asin(clamp(d.y, -1.0, 1.0));
        let row = floor(up * 90.0);
        let grid = vec2f((atan2(d.z, d.x) + 3.2) * 90.0 * max(cos(row / 90.0), 0.1), up * 90.0);
        let cell = floor(grid);
        let luck = fract(sin(vec3f(dot(cell, vec2f(127.1, 311.7)), dot(cell, vec2f(269.5, 183.3)), dot(cell, vec2f(419.2, 371.9)))) * 43758.5453);
        let size = length(fract(grid) - 0.2 - 0.6 * luck.xy);
        let star = step(0.80, luck.z) * (1.0 - smoothstep(0.0, 0.11, size)) * (0.35 + 3.0 * (luck.z - 0.80));
        c += vec3f(0.85, 0.92, 1.0) * star * (1.0 - smoothstep(0.045, 0.10, c.r)) * smoothstep(0.03, 0.2, d.y);
        // Lune, à la place du soleil
        let off = acos(clamp(dot(d, view.sun.xyz), -1.0, 1.0));
        c += vec3f(0.16, 0.19, 0.25) * exp(-off * 14.0);
        c = mix(c, vec3f(0.93, 0.94, 0.90) * (0.90 + 0.10 * sin(d.x * 210.0) * sin(d.y * 170.0)), 1.0 - smoothstep(0.0185, 0.0205, off));
    }
    return vec4f(c, 5000.0);
}
"#;

/// Selon normal.x : 0 fumée et poussière (disque flou), 1 trace de pneu (bande), 2 halo de phare.
const SPRITE: &str = r#"
struct Puff { @builtin(position) at: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f, @location(2) kind: f32 }
@vertex fn puff(v: Vertex) -> Puff { return Puff(view.camera * vec4f(v.pos, 1.0), v.uv, v.color, v.normal.x * 255.0); }
@fragment fn sprite(v: Puff) -> @location(0) vec4f {
    let p = v.uv * 2.0 - 1.0;
    if (v.kind > 1.5) {
        let r = max(1.0 - length(p), 0.0);
        return vec4f(v.color.rgb, v.color.a * (0.45 * r * r * r + smoothstep(0.72, 0.95, r)));
    }
    let a = select(pow(max(1.0 - dot(p, p), 0.0), 1.5), 1.0 - smoothstep(0.7, 1.0, abs(p.x)), v.kind > 0.5);
    return vec4f(v.color.rgb * (1.0 - 0.84 * view.night.x), v.color.a * a);
}
"#;

/// Effets appliqués à l'image finie. `rays` et `eye` : caméra ; `before` : caméra de l'image précédente.
const POST: &str = r#"
struct Post {
    before: mat4x4f,
    rays: mat4x4f,
    eye: vec4f,
    opts: vec4f,
    cars: array<vec4f, 16>,
}
@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var edge: sampler;
@group(0) @binding(2) var scene: texture_2d<f32>;
@group(0) @binding(3) var aomap: texture_2d<f32>;
@group(0) @binding(4) var glowNear: texture_2d<f32>;
@group(0) @binding(5) var glowFar: texture_2d<f32>;

fn pick(t: texture_2d<f32>, uv: vec2f) -> vec4f { return textureSampleLevel(t, edge, uv, 0.0); }
fn dir(uv: vec2f) -> vec3f { return (post.rays * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 0.0)).xyz; }

// Occlusion ambiante : part du voisinage qui masque chaque point. Sortie : lumière, profondeur.
fn at(uv: vec2f) -> vec3f { return dir(uv) * pick(scene, uv).a; }
fn shorter(a: vec3f, b: vec3f) -> vec3f { return select(b, a, dot(a, a) < dot(b, b)); }
@fragment fn occlusion(v: Corner) -> @location(0) vec4f {
    const RADIUS = 0.7;
    const COUNT = 14;
    let z = pick(scene, v.uv).a;
    if (z > 60.0) { return vec4f(1.0, z, 0.0, 1.0); }
    let p = at(v.uv);
    let t = 1.0 / vec2f(textureDimensions(scene));
    let dx = shorter(at(v.uv + vec2f(t.x, 0.0)) - p, p - at(v.uv - vec2f(t.x, 0.0)));
    let dy = shorter(at(v.uv + vec2f(0.0, t.y)) - p, p - at(v.uv - vec2f(0.0, t.y)));
    var n = normalize(cross(dx, dy) + vec3f(1e-9));
    if (dot(n, p) > 0.0) { n = -n; }
    let reach = min(RADIUS / (2.0 * z * vec2f(length(post.rays[0].xyz), length(post.rays[1].xyz))), vec2f(0.15));
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(v.at.xy, vec2f(0.06711056, 0.00583715))));
    var hidden = 0.0;
    for (var i = 0; i < COUNT; i++) {
        let a = turn + f32(i) * 2.3999632;
        let r = (f32(i) + 0.5) / f32(COUNT);
        let q = at(v.uv + vec2f(cos(a), sin(a)) * reach * r) - p;
        let d = max(length(q), 1e-4);
        hidden += max(dot(q / d, n) - 0.15 - z * 0.004, 0.0) * (1.0 - smoothstep(0.3, 1.0, d / RADIUS));
    }
    let ao = clamp(1.0 - hidden / f32(COUNT) * 2.6, 0.0, 1.0);
    return vec4f(mix(ao, 1.0, smoothstep(25.0, 60.0, z)), z, 0.0, 1.0);
}

// Lueur : extraction des hautes lumières, réduction, puis flou gaussien séparé.
// opts.x : 0 extraction, 1 réduction, 2 flou ; yz : direction du flou
@fragment fn glow(v: Corner) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(scene));
    var c = vec3f(0.0);
    if (post.opts.x > 1.5) {
        for (var i = -6; i <= 6; i++) { c += pick(scene, v.uv + post.opts.yz * t * f32(i)).rgb * exp(-f32(i * i) / 14.0); }
        return vec4f(c / 6.62, 1.0);
    }
    for (var k = 0; k < 4; k++) {
        let s = pick(scene, v.uv + t * vec2f(select(1.0, -1.0, k % 2 == 0), select(1.0, -1.0, k < 2)));
        var light = s.rgb;
        if (post.opts.x < 0.5) {
            light = min(undisplay(light), vec3f(10.0));
            light *= smoothstep(1.4, 5.0, max(light.r, max(light.g, light.b))) * select(1.0, 0.35, s.a > 4000.0);
        }
        c += light * 0.25;
    }
    return vec4f(c, 1.0);
}

// Image finale : flou de mouvement, occlusion, lueur.
// opts : occlusion, lueur, durée du flou, nombre de voitures
// Les voitures suivent la caméra : elles restent nettes, et ne bavent pas sur la piste.
fn onCar(p: vec3f) -> bool {
    for (var i = 0; i < i32(post.opts.w); i++) {
        let d = p - post.cars[i * 2].xyz;
        let f = post.cars[i * 2 + 1].xy;
        let q = abs(vec2f(dot(d.xz, vec2f(f.y, -f.x)), dot(d.xz, f)));
        if (q.x < 1.05 && q.y < 2.45 && d.y > -0.64 && d.y < 1.3) { return true; }
    }
    return false;
}
@fragment fn compose(v: Corner) -> @location(0) vec4f {
    let s = pick(scene, v.uv);
    var c = s.rgb;
    if (post.opts.z > 0.0) {
        let world = post.eye.xyz + dir(v.uv) * s.a;
        let before = post.before * vec4f(world, 1.0);
        if (before.w > 0.1 && !onCar(world)) {
            var m = (v.uv - vec2f(before.x / before.w * 0.5 + 0.5, 0.5 - before.y / before.w * 0.5)) * post.opts.z;
            m *= min(1.0, 0.035 / max(length(m), 1e-6));
            let noise = fract(52.9829189 * fract(dot(v.at.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
            var total = 1.0;
            let still = length(m * vec2f(textureDimensions(scene))) < 0.75;   // moins d'un pixel : rien à flouter
            for (var i = 0; i < 9 && !still; i++) {
                let uv = clamp(v.uv + m * ((f32(i) + 0.5 + noise) / 9.0 - 0.5), vec2f(0.0), vec2f(1.0));
                let q = pick(scene, uv);
                if (onCar(post.eye.xyz + dir(uv) * q.a)) { continue; }
                c += q.rgb;
                total += 1.0;
            }
            c /= total;
        }
    }
    if (post.opts.x > 0.5 && s.a < 70.0) {            // au-delà de 60 m, l'occlusion est nulle
        // Le bruit a un motif d'environ 4 x 4 pixels : on le lisse sans franchir les bords
        let t = 1.0 / vec2f(textureDimensions(aomap));
        var sum = 0.0;
        var total = 0.0;
        for (var x = -2; x < 2; x++) {
            for (var y = -2; y < 2; y++) {
                let q = pick(aomap, v.uv + (vec2f(f32(x), f32(y)) + 0.5) * t).rg;
                let w = 1.0 / (0.02 + abs(q.g - s.a) / max(s.a, 0.1));
                sum += q.r * w;
                total += w;
            }
        }
        c *= sum / total;
    }
    if (post.opts.y > 0.5) {
        let light = pick(glowNear, v.uv).rgb * 0.10 + pick(glowFar, v.uv).rgb * 0.12;
        c = display(undisplay(c) + light);
    }
    return vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

pub fn object() -> String {
    [COMMON, LIGHTING, SOLID, OBJECT].concat()
}

pub fn terrain() -> String {
    [COMMON, LIGHTING, SOLID, TERRAIN].concat()
}

pub fn sky() -> String {
    [COMMON, LIGHTING, SKY, SPRITE].concat()
}

pub fn post() -> String {
    [crate::engine::FULLSCREEN, COMMON, POST].concat()
}
