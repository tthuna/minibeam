//! Shaders GLSL 1.40 : ce que garantit le contexte OpenGL 3.1 ouvert par miniquad.

const COMMON: &str = r#"#version 140
uniform mat4 mvp;
uniform mat4 model;
uniform mat4 light;
uniform vec4 eye;    // xyz, w : temps
uniform vec4 sun;    // direction, w : 1 dans le garage
vec3 display(vec3 c) { return pow((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3(1.0 / 2.2)); }
uniform vec4 night;  // x : 1 la nuit, y : nombre de voitures dans lamps
"#;

const LIGHTING: &str = r#"
uniform sampler2D shadowmap;
uniform sampler2D envmap;
// Par voiture : milieu des deux phares et demi-écart ; direction (longueur = éclat) et éclat des feux arrière
uniform vec4 lamps[16];
vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }
vec3 envRaw(vec3 d, float lod) {
    vec2 uv = vec2(atan(d.z, d.x) / 6.2831853 + 0.5, acos(clamp(d.y, -1.0, 1.0)) / 3.1415927);
    vec3 c = textureLod(envmap, uv, lod).rgb;
    if (night.x < 0.5) return c;
    // Nuit tirée du ciel de jour : bleu sombre, nuages gris
    float light = dot(c, vec3(0.3, 0.5, 0.2));
    float cloud = clamp((c.r / max(c.b, 0.01) - 0.55) * 2.2, 0.0, 1.0);
    return mix(vec3(0.030, 0.043, 0.085), vec3(0.135, 0.155, 0.205), cloud * light * light);
}
vec3 env(vec3 d, float lod) {
    vec3 c = linear(envRaw(d, lod));
    // Le panorama est en 8 bits : on redonne de l'énergie aux hautes lumières
    c *= 1.0 + 2.0 * smoothstep(0.6, 1.0, max(c.r, max(c.g, c.b)));
    // Hors du garage, le bas du panorama est une brume : on y met le sol
    return sun.w > 0.5 ? c : mix(vec3(0.075, 0.085, 0.05) * (1.0 - 0.93 * night.x), c, smoothstep(-0.06, 0.03, d.y));
}
float shadow(vec3 world, vec3 n) {
    vec4 q = light * vec4(world + n * max(0.05, 150.0 / float(textureSize(shadowmap, 0).x)), 1.0);
    vec3 p = q.xyz * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
    float lit = 0.0;
    float texel = 1.0 / float(textureSize(shadowmap, 0).x);
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            lit += step(p.z - 0.0003, textureLod(shadowmap, p.xy + vec2(x, y) * texel * 1.2, 0.0).r);
    vec2 edge = 1.0 - smoothstep(vec2(0.42), vec2(0.5), abs(p.xy - 0.5));
    return mix(1.0, lit / 9.0, edge.x * edge.y);
}
// Phares et feux arrière de toutes les voitures, pour une surface de normale n
vec3 beams(vec3 world, vec3 n) {
    vec3 total = vec3(0.0);
    for (int i = 0; i < int(night.y); i++) {
        vec4 a = lamps[i * 2], b = lamps[i * 2 + 1];
        if (distance(world, a.xyz) > 160.0) continue;
        float power = length(b.xyz);
        vec3 dir = b.xyz / max(power, 1e-4);
        vec3 side = normalize(vec3(dir.z, 0.0, -dir.x));
        vec3 up = cross(dir, side);
        for (float s = -1.0; s < 2.0 && power > 0.02; s += 2.0) {
            vec3 d = world - a.xyz - side * a.w * s;
            float far = length(d);
            vec3 l = d / far;
            float ahead = dot(l, dir);
            if (ahead < 0.2) continue;
            float wide = dot(l, side) / ahead - s * 0.03, high = dot(l, up) / ahead;
            // Feux de croisement : tache vive sous la coupure, large nappe devant, peu de lumière au-dessus
            float spot = exp(-wide * wide * 22.0) * (0.10 + 0.90 * smoothstep(0.045, -0.015, high));
            float fill = 0.35 * exp(-wide * wide * 2.6) * smoothstep(0.10, -0.08, high);
            float facing = smoothstep(-0.02, 0.10, -dot(n, l)) * (0.55 - 0.45 * dot(n, l));
            total += vec3(1.0, 0.91, 0.74) * power * (spot + fill) * facing * 6.0 / (1.0 + far * far / 1500.0);
        }
        if (b.w > 0.0) {
            // Lueur rouge derrière la voiture ; pour feux seuls (stop), la direction est donnée sans éclat
            vec3 d = world - (a.xyz - dir * 4.25);
            float far = dot(d, d);
            if (power > 0.0 && far < 60.0)
                total += vec3(1.0, 0.035, 0.02) * b.w * max(0.15 - dot(n, normalize(d)), 0.0) * smoothstep(0.3, -0.5, dot(d, dir)) / (0.6 + far);
        }
    }
    return total;
}
vec3 sunColor() { if (night.x > 0.5) return vec3(0.17, 0.21, 0.31); return sun.w > 0.5 ? vec3(1.25, 1.22, 1.16) : vec3(3.1, 2.8, 2.4); }
vec3 ambient(vec3 n) {
    if (sun.w > 0.5) return env(n, 6.0) * 1.5 + 0.10;
    if (night.x > 0.5) return vec3(0.055, 0.070, 0.115) * (0.65 + 0.35 * n.y);
    vec3 sky = env(normalize(vec3(n.x, abs(n.y) + 0.25, n.z)), 7.0) * 1.25;
    return mix(vec3(0.13, 0.135, 0.09), sky, n.y * 0.5 + 0.5);
}
// Mise en image : ACES puis gamma, et brume atmosphérique vers l'horizon.
// Non bornée à 1 : le post-traitement y retrouve l'intensité des hautes lumières.
vec3 finish(vec3 c, vec3 world) {
    c = display(max(c, vec3(0.0)) * 0.82);
    if (sun.w > 0.5) return c;
    vec3 d = world - eye.xyz;
    float dist = length(d);
    vec3 haze = envRaw(normalize(vec3(d.x, dist * 0.04, d.z)), 7.0);
    return mix(c, haze, 1.0 - exp(-pow(dist / 1500.0, 1.4)));
}
"#;

pub const OBJECT_VS: &str = r#"
uniform vec4 opts;       // x : déformation active, y : frein, z : passe d'ombre, w : éclat des phares
uniform vec4 hinge;      // phares escamotables : charnière (y, z), angle, w : 1 pour percer la carrosserie
uniform vec4 rest[40];
uniform vec4 delta[40];
in vec3 pos;
in vec2 uv;
in vec4 normal;
in vec4 color;
out vec3 vWorld;
out vec3 vBent;
out vec3 vLocal;
// centroid : sans lui, le MSAA extrapole hors des facettes fines et sème des points blancs
centroid out vec3 vNormal;
centroid out vec2 vUv;
out vec4 vColor;
void main() {
    vec3 p = pos, n = (normal.xyz - 128.0) / 127.0;
    if (hinge.z != 0.0 && normal.w > 0.5) {
        // Comme turn() dans lamps.rs
        float s = sin(hinge.z), c = cos(hinge.z);
        vec2 q = p.yz - hinge.xy;
        p.yz = hinge.xy + vec2(q.x * c + q.y * s, q.y * c - q.x * s);
        n.yz = vec2(n.y * c + n.z * s, n.z * c - n.y * s);
    }
    vLocal = p;
    if (opts.x > 0.5) {
        // Chaque sommet suit les nœuds physiques les plus proches
        vec3 sum = vec3(0.0);
        float total = 0.0;
        for (int i = 0; i < 40; i++) {
            vec3 q = vLocal - rest[i].xyz;
            float w = 1.0 / (dot(q, q) + 0.015);
            w *= w;
            sum += delta[i].xyz * w;
            total += w;
        }
        p += sum / total;
    }
    vWorld = (model * vec4(p, 1.0)).xyz;
    vBent = p;
    vNormal = mat3(model) * n;
    vUv = uv;
    vColor = vec4(color.rgb / 255.0, color.a);
    gl_Position = mvp * vec4(p, 1.0);
}
"#;

pub const OBJECT_FS: &str = r#"
uniform vec4 opts;
uniform vec4 paint;      // couleur, w : 1 pour une carrosserie
uniform vec4 hinge;
uniform vec4 hole;       // logement des phares escamotables : z puis |x|, minimum et maximum
uniform sampler2D tex;
in vec3 vWorld;
in vec3 vBent;
in vec3 vLocal;
centroid in vec3 vNormal;
centroid in vec2 vUv;
in vec4 vColor;
out vec4 frag;
void main() {
    vec4 t = texture(tex, vUv);
    int m = int(vColor.a + 0.5);
    if (m == 5 && t.a < 0.4) discard;
    if (hinge.w > 0.5 && m == 1 && vLocal.z > hole.x && vLocal.z < hole.y && abs(vLocal.x) > hole.z
        && abs(vLocal.x) < hole.w && vLocal.y > hinge.x - 0.2) discard;
    if (opts.z > 0.5) { frag = vec4(1.0); return; }

    vec3 view = normalize(eye.xyz - vWorld);
    vec3 n = normalize(vNormal);
    if (opts.x > 0.5) {
        // Normale corrigée par l'écart entre la facette intacte et la facette déformée,
        // en repère local : loin de l'origine, les dérivées en repère monde sont trop bruitées
        vec3 a = cross(dFdx(vLocal), dFdy(vLocal));
        vec3 b = cross(dFdx(vBent), dFdy(vBent));
        if (dot(a, a) > 1e-20 && dot(b, b) > 1e-20) n = normalize(n + mat3(model) * (normalize(b) - normalize(a)) * 0.9);
    }
    if (m != 5 && dot(n, view) < 0.0) n = -n;

    vec3 albedo = linear(t.rgb) * vColor.rgb;
    vec3 f0 = vec3(0.04);
    float rough = 0.9, mirror = 0.0, ao = 1.0;
    vec3 glow = vec3(0.0);
    if (m == 1) {
        // Alpha de la texture : 1 peinture, 0.5 vitre, 0.25 optique, 0 plastique
        float lacquer = smoothstep(0.5, 0.62, t.a) * t.a;
        // Le bord des joints mélange blanc et noir : on retire la part de blanc
        albedo = max(linear(t.rgb) - lacquer * (1.0 - paint.rgb), vec3(0.0));
        bool matte = t.a < 0.12;
        bool lamp = t.a > 0.15 && t.a < 0.35;
        rough = matte ? 0.7 : 0.04;
        mirror = matte ? 0.0 : 1.0;
        if (t.a > 0.4 && t.a < 0.6) { f0 = vec3(0.08); albedo *= 0.5; }
        if (lamp && t.r > 0.45 && t.g < 0.2 && vLocal.z < -1.8)
            glow = vec3(1.0, 0.03, 0.02) * (opts.y > 0.5 ? 3.0 : mix(0.12, 0.75, opts.w));
        if (lamp && vLocal.z > 1.7 && vLocal.y > 0.16 && abs(vLocal.x) > 0.3 && t.r - t.b < 0.1)
            glow = vec3(1.0, 0.95, 0.82) * smoothstep(0.55, 0.92, t.b) * mix(0.10, 3.2, opts.w);
    } else if (m == 2) { f0 = max(albedo, vec3(0.1)); albedo *= 0.35; rough = 0.35; mirror = 1.0; }
    else if (m == 3) { rough = 0.85; }
    else if (m == 4) {
        glow = vColor.rgb * linear(t.rgb) * 2.6;
        // Optique en relief d'une voiture : du verre, tant que les phares sont éteints
        if (paint.a > 0.5) { glow *= mix(0.05, 1.5 * vColor.r, opts.w); albedo *= 0.55; f0 = vec3(0.10); rough = 0.06; mirror = 1.0; }
    }
    else if (m == 8) {
        bool third = abs(vColor.r - 0.5) < 0.02;        // troisième feu stop : au freinage seulement
        glow = vec3(1.0, 0.03, 0.02) * (opts.y > 0.5 ? 4.0 : third ? 0.1 : mix(0.1, 0.8, opts.w));
    }
    else if (m == 9) { f0 = albedo; albedo *= 0.1; rough = 0.08; mirror = 1.0; }
    else if (m == 10) { rough = 0.5; mirror = 0.25; }
    else if (m == 11) { albedo = paint.rgb; rough = 0.04; mirror = 1.0; }
    else if (m == 12) { rough = 0.22; mirror = 0.9; }
    // Voiture : le dessous et les passages de roue reçoivent peu de ciel
    if (paint.a > 0.5) ao = mix(0.35, 1.0, smoothstep(-0.36, 0.25, vLocal.y));

    float lit = shadow(vWorld, m == 5 ? vec3(0.0) : n);
    float ndl = max(dot(n, sun.xyz), 0.0);
    if (m == 5) { albedo *= 0.55; ndl = 0.35 + 0.65 * max(dot(n, sun.xyz) * 0.6 + 0.4, 0.0); lit = 1.0; }
    vec3 c = albedo * (sunColor() * ndl * lit + ambient(n) * ao + beams(vWorld, m == 5 ? normalize(view + n * 0.3) : n));

    vec3 h = normalize(view + sun.xyz);
    float nv = max(dot(n, view), 0.0);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0) * (1.0 - rough * 0.8);
    float power = mix(900.0, 12.0, sqrt(rough));
    if (m != 5) c += sunColor() * lit * ndl * fresnel * pow(max(dot(n, h), 0.0), power) * (power + 8.0) / 26.0;
    if (mirror > 0.0) c += env(reflect(-view, n), 0.5 + rough * 8.0) * fresnel * mirror * mix(0.5, 1.0, ao);
    frag = vec4(finish(c + glow, vWorld), 1.0 / gl_FragCoord.w); // alpha : profondeur en mètres
}
"#;

pub const TERRAIN_FS: &str = r#"
uniform vec4 opts;       // y : cartes en tuiles, z : écart des places de la grille
uniform vec4 map;        // demi-étendues x et z, abscisse du départ, w : 1 au col de montagne, 2 sur autoroute
uniform vec4 cars[16];   // position et cap de chaque voiture : occlusion au sol
uniform sampler2D surfacemap;
uniform sampler2D alongmap;
uniform sampler2D tilemap;
uniform sampler2D asphaltTex;
uniform sampler2D asphaltNormal;
uniform sampler2D grassTex;
uniform sampler2D grassNormal;
uniform sampler2D gravelTex;
uniform sampler2D gravelNormal;
in vec3 vWorld;
centroid in vec3 vNormal;
out vec4 frag;
// Pixel du circuit vers pixel des cartes ; en tuiles, comme Tiles::pixel dans track.rs
ivec2 place(ivec2 p) {
    if (opts.y < 0.5) return clamp(p, ivec2(0), textureSize(surfacemap, 0) - 1);
    p = clamp(p, ivec2(0), ivec2(map.xy * 2.0) - 1);
    vec4 t = texelFetch(tilemap, p / 64, 0);
    int tile = int(t.r * 255.0 + 0.5) * 256 + int(t.g * 255.0 + 0.5);
    return ivec2(tile % 64, tile / 64) * 64 + p % 64;
}
// Interpolation à la main : les distances sont codées sur deux octets
vec4 surfaceAt(ivec2 p) {
    vec4 s = texelFetch(surfacemap, place(p), 0);
    return vec4((s.r * 65280.0 + s.g * 255.0) / 65535.0 * 128.0 - 64.0, (s.ba * 2.0 - 1.0) * 8.0, 0.0);
}
vec4 alongAt(ivec2 p) {
    vec4 s = texelFetch(alongmap, place(p), 0);
    if (opts.y > 0.5) {
        // Abscisse sur 23 bits, en 1/256 m ; le bit de tête du troisième octet marque les vibreurs
        float low = floor(s.b * 255.0 + 0.5), kerb = step(128.0, low);
        return vec4((floor(s.r * 255.0 + 0.5) * 256.0 + floor(s.g * 255.0 + 0.5)) * 0.5 + (low - 128.0 * kerb) / 256.0,
                    kerb, (s.a * 2.0 - 1.0) * 12.0, 0.0);
    }
    return vec4((s.r * 65280.0 + s.g * 255.0) / 65535.0 * 8192.0, s.b, (s.a * 2.0 - 1.0) * 12.0, 0.0);
}
#define BILINEAR(f, q) mix(mix(f(ivec2(floor(q))), f(ivec2(floor(q)) + ivec2(1, 0)), fract(q).x), mix(f(ivec2(floor(q)) + ivec2(0, 1)), f(ivec2(floor(q)) + ivec2(1, 1)), fract(q).x), fract(q).y)
float band(float x, float a, float b, float w) { return smoothstep(a - w, a + w, x) * (1.0 - smoothstep(b - w, b + w, x)); }
void main() {
    vec2 xz = vWorld.xz;
    float pass = map.w == 1.0 ? 1.0 : 0.0, motorway = map.w == 2.0 ? 1.0 : 0.0;
    vec3 n = normalize(vNormal);
    float grain = texture(grassTex, xz / 37.0).g;       // variations à grande échelle
    float blotch = texture(grassTex, xz / 61.0).g;

    // Herbe : deux échelles mêlées pour casser la répétition
    vec3 g1 = texture(grassTex, xz / 2.3).rgb, g2 = texture(grassTex, xz.yx / 9.1).rgb;
    float lum = dot(mix(g1, g2, 0.4), vec3(0.35, 0.5, 0.15));
    vec3 albedo = mix(vec3(0.012, 0.030, 0.006), vec3(0.085, 0.125, 0.030), smoothstep(0.2, 0.75, lum));
    albedo *= 0.75 + 0.75 * grain;
    albedo = mix(albedo, albedo * vec3(1.35, 1.12, 0.8), smoothstep(0.5, 0.75, texture(grassTex, xz / 143.0).r));
    vec3 bump = texture(grassNormal, xz / 2.3).xyz;
    vec3 gravelC = linear(texture(gravelTex, xz / 2.0).rgb), gravelN = texture(gravelNormal, xz / 2.0).xyz;
    vec3 tarC = linear(texture(asphaltTex, xz / 2.7).rgb), tarN = texture(asphaltNormal, xz / 2.7).xyz;
    float bumpiness = 0.9, gloss = 0.0;
    // Au col : sous-bois plus sombre, et terre à nu dans les pentes raides
    albedo *= mix(1.0, 0.72, pass);
    float bare = pass * (1.0 - smoothstep(0.80, 0.90, n.y + (g1.g - 0.35) * 0.12));
    albedo = mix(albedo, gravelC * vec3(0.26, 0.20, 0.14), bare);
    bump = mix(bump, gravelN, bare);

    if (abs(xz.x) < map.x && abs(xz.y) < map.y) {
        vec2 q = xz + map.xy - 0.5;
        vec4 s = BILINEAR(surfaceAt, q);
        float ragged = (g1.g - 0.35) * 0.5;             // bord irrégulier des matériaux
        float px = max(length(eye.xyz - vWorld) * 0.0012, 0.01);

        float gravel = 1.0 - smoothstep(-0.15, 0.15, s.z + ragged);
        albedo = mix(albedo, gravelC * vec3(0.55, 0.48, 0.38) * (0.75 + 0.5 * grain), gravel);
        bump = mix(bump, gravelN, gravel);

        vec3 tar = vec3(dot(tarC, vec3(0.33))) * vec3(1.0, 1.0, 1.03);
        tar = (0.042 + tar * 3.0) * (0.5 + 0.95 * blotch);
        float road = 1.0 - smoothstep(-0.12, 0.12, s.y + ragged * 0.5);
        float track = 1.0 - smoothstep(-px, px, s.x);
        float hard = max(road, track);
        albedo = mix(albedo, tar * 1.25, road);

        if (s.x < 3.0) {
            vec4 a = BILINEAR(alongAt, q);
            // Gomme déposée sur la trajectoire
            float streaks = textureLod(grassTex, vec2(a.z / 7.0, a.x / 160.0), 2.0).g;
            vec3 racing = tar * mix(1.0, 0.35 + 0.7 * streaks, (1.0 - motorway) * (1.0 - smoothstep(1.2, 4.6, abs(a.z))));
            float white = (1.0 - motorway) * band(s.x, -0.27, -0.12, px);
            // Ligne de départ en damier, puis cases de la grille
            float d = a.x - map.z;
            float check = mod(floor(d / 0.4) + floor(a.z / 0.4), 2.0);
            racing = mix(racing, vec3(check * 0.6 + 0.015), band(d, -0.6, 0.6, px));
            for (int k = 0; k < 8; k++) {
                float slot = d + 5.6 + float(k) * 9.0;
                float lat = a.z - (k % 2 == 0 ? 1.0 : -1.0) * opts.z;
                white = max(white, band(slot, -0.1, 0.1, px) * band(lat, -1.2, 1.2, px));
                white = max(white, band(slot, -0.9, 0.0, px) * max(band(lat, -1.2, -1.05, px), band(lat, 1.05, 1.2, px)));
            }
            racing = mix(racing, vec3(0.62) * (0.75 + 0.5 * blotch), white * 0.9);
            // Ligne centrale jaune de la route de montagne, interrompue sur la grille
            float middle = pass * band(a.z, -0.07, 0.07, px) * smoothstep(1.0, 2.0, d);
            racing = mix(racing, vec3(0.60, 0.33, 0.03) * (0.75 + 0.5 * blotch), middle * 0.9);
            if (motorway > 0.5) {
                // Chaussée claire, bords continus et trois lignes de voies : 6 m peints, 12 m de vide
                float lane = band(mod(a.x, 18.0), 0.0, 6.0, px);
                float lines = max(band(a.z, 8.45, 8.70, px), band(a.z, -6.75, -6.45, px));
                for (int k = 0; k < 3; k++) {
                    float c = 4.82 - 3.75 * float(k);
                    lines = max(lines, band(a.z, c - 0.08, c + 0.08, px) * lane);
                }
                float joint = band(mod(a.z + 6.6, 3.75), 0.28, 0.32, px * 0.5);
                racing = mix(racing * 1.35, vec3(0.66) * (0.8 + 0.4 * blotch), lines * 0.92) * (1.0 - 0.25 * joint);
            }
            albedo = mix(albedo, racing, track);
            gloss = track;
            // Vibreurs rouges et blancs
            float kerb = band(s.x, 0.0, 1.1, px) * smoothstep(0.45, 0.55, a.y);
            float stripe = smoothstep(-0.1, 0.1, sin(a.x * 3.14159 / 1.2));
            vec3 kerbC = mix(vec3(0.50, 0.025, 0.02), vec3(0.62), stripe) * (0.8 + tarC.g * 8.0);
            albedo = mix(albedo, kerbC, kerb);
            n = normalize(n + vec3(sin((xz.x + xz.y) * 10.5) * 0.12 * kerb, 0.0, 0.0));
            hard = max(hard, kerb);
        }
        bump = mix(bump, tarN, hard);
        bumpiness = mix(bumpiness, 0.5, hard);
    }
    float near = exp(-length(eye.xyz - vWorld) / 70.0);
    bump = (bump * 2.0 - 1.0) * bumpiness * near;
    n = normalize(n + vec3(bump.x, 0.0, -bump.y));

    float ao = 1.0;
    for (int i = 0; i < 8; i++) {
        if (cars[i * 2].w < 0.5) continue;
        vec3 d = vWorld - cars[i * 2].xyz;
        vec2 f = cars[i * 2 + 1].xy;
        vec2 p = abs(vec2(dot(d.xz, vec2(f.y, -f.x)), dot(d.xz, f))) - vec2(0.70, 1.95);
        float gap = length(max(p, 0.0)) + min(max(p.x, p.y), 0.0) + max(-d.y - 0.75, 0.0);
        ao = min(ao, mix(0.25, 1.0, smoothstep(-0.35, 0.65, gap)));
    }
    float lit = shadow(vWorld, n);
    float ndl = max(dot(n, sun.xyz), 0.0);
    vec3 c = albedo * ((sunColor() * ndl * lit + ambient(n)) * ao + beams(vWorld, n));
    // Reflet rasant de l'enrobé face au soleil
    vec3 view = normalize(eye.xyz - vWorld);
    float fres = pow(1.0 - max(dot(n, view), 0.0), 5.0);
    c += sunColor() * lit * gloss * (0.03 + 0.25 * fres) * pow(max(dot(n, normalize(view + sun.xyz)), 0.0), 24.0);
    c += env(reflect(-view, n), 6.0) * fres * 0.25 * gloss * ao;
    frag = vec4(finish(c, vWorld), 1.0 / gl_FragCoord.w);
}
"#;

pub const SKY_VS: &str = r#"
in vec3 pos;
in vec2 uv;
in vec4 normal;
in vec4 color;
out vec3 vDir;
void main() {
    vDir = (model * vec4(pos, 0.0)).xyz;
    gl_Position = vec4(pos.xy, 0.99999, 1.0);
}
"#;

pub const SKY_FS: &str = r#"
in vec3 vDir;
out vec4 frag;
void main() {
    vec3 d = normalize(vDir);
    vec3 haze = envRaw(normalize(vec3(d.x, 0.04, d.z)), 7.0);
    vec3 c = mix(haze, envRaw(d, 0.0), smoothstep(0.0, 0.12, d.y));
    if (night.x > 0.5) {
        // Étoiles : une au plus par case d'une grille posée sur la sphère, cachées par les nuages
        float row = floor(asin(d.y) * 90.0);
        vec2 grid = vec2((atan(d.z, d.x) + 3.2) * 90.0 * max(cos(row / 90.0), 0.1), asin(d.y) * 90.0);
        vec2 cell = floor(grid);
        vec3 luck = fract(sin(vec3(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)), dot(cell, vec2(419.2, 371.9)))) * 43758.5453);
        float size = length(fract(grid) - 0.2 - 0.6 * luck.xy);
        float star = step(0.80, luck.z) * smoothstep(0.11, 0.0, size) * (0.35 + 3.0 * (luck.z - 0.80));
        c += vec3(0.85, 0.92, 1.0) * star * smoothstep(0.10, 0.045, c.r) * smoothstep(0.03, 0.2, d.y);
        // Lune, à la place du soleil
        float off = acos(clamp(dot(d, sun.xyz), -1.0, 1.0));
        c += vec3(0.16, 0.19, 0.25) * exp(-off * 14.0);
        c = mix(c, vec3(0.93, 0.94, 0.90) * (0.90 + 0.10 * sin(d.x * 210.0) * sin(d.y * 170.0)), smoothstep(0.0205, 0.0185, off));
    }
    frag = vec4(c, 5000.0);
}
"#;

pub const SPRITE_VS: &str = r#"
in vec3 pos;
in vec2 uv;
in vec4 normal;
in vec4 color;
out vec2 vUv;
out vec4 vColor;
out float vKind;
void main() {
    vUv = uv;
    vColor = color / 255.0;
    vKind = normal.x;
    gl_Position = mvp * vec4(pos, 1.0);
}
"#;

/// Selon normal.x : 0 fumée et poussière (disque flou), 1 trace de pneu (bande), 2 halo de phare.
pub const SPRITE_FS: &str = r#"
in vec2 vUv;
in vec4 vColor;
in float vKind;
out vec4 frag;
void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float a = vKind > 0.5 ? 1.0 - smoothstep(0.7, 1.0, abs(p.x)) : pow(max(1.0 - dot(p, p), 0.0), 1.5);
    if (vKind > 1.5) {
        float r = max(1.0 - length(p), 0.0);
        frag = vec4(vColor.rgb, vColor.a * (0.45 * r * r * r + smoothstep(0.72, 0.95, r)));
        return;
    }
    frag = vec4(vColor.rgb * (1.0 - 0.84 * night.x), vColor.a * a);
}
"#;

pub const POST_VS: &str = r#"
in vec3 pos;
in vec2 uv;
in vec4 normal;
in vec4 color;
out vec2 vUv;
void main() {
    vUv = pos.xy * 0.5 + 0.5;
    gl_Position = vec4(pos.xy, 0.0, 1.0);
}
"#;

/// Occlusion ambiante : part du voisinage qui masque chaque point. Sortie : lumière, profondeur.
pub const AO_FS: &str = r#"
uniform sampler2D scene;
in vec2 vUv;
out vec4 frag;
const float RADIUS = 0.7;
const int COUNT = 14;
vec3 at(vec2 uv) { return mat3(model) * vec3(uv * 2.0 - 1.0, 1.0) * textureLod(scene, uv, 0.0).a; }
vec3 shorter(vec3 a, vec3 b) { return dot(a, a) < dot(b, b) ? a : b; }
void main() {
    float z = textureLod(scene, vUv, 0.0).a;
    frag = vec4(1.0, z, 0.0, 1.0);
    if (z > 60.0) return;
    vec3 p = at(vUv);
    vec2 t = 1.0 / vec2(textureSize(scene, 0));
    vec3 dx = shorter(at(vUv + vec2(t.x, 0.0)) - p, p - at(vUv - vec2(t.x, 0.0)));
    vec3 dy = shorter(at(vUv + vec2(0.0, t.y)) - p, p - at(vUv - vec2(0.0, t.y)));
    vec3 n = normalize(cross(dx, dy) + vec3(1e-9));
    if (dot(n, p) > 0.0) n = -n;
    vec2 reach = min(RADIUS / (2.0 * z * vec2(length(model[0].xyz), length(model[1].xyz))), vec2(0.15));
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float hidden = 0.0;
    for (int i = 0; i < COUNT; i++) {
        float a = turn + float(i) * 2.3999632, r = (float(i) + 0.5) / float(COUNT);
        vec3 q = at(vUv + vec2(cos(a), sin(a)) * reach * r) - p;
        float d = max(length(q), 1e-4);
        hidden += max(dot(q / d, n) - 0.15 - z * 0.004, 0.0) * (1.0 - smoothstep(0.3, 1.0, d / RADIUS));
    }
    float ao = clamp(1.0 - hidden / float(COUNT) * 2.6, 0.0, 1.0);
    frag.r = mix(ao, 1.0, smoothstep(25.0, 60.0, z));
}
"#;

const UNDISPLAY: &str = r#"
// Inverse exact de display()
vec3 undisplay(vec3 c) {
    vec3 y = pow(clamp(c, 0.0, 1.009), vec3(2.2));
    vec3 a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y;
    return (sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a);
}
"#;

/// Lueur : extraction des hautes lumières, réduction, puis flou gaussien séparé.
pub const GLOW_FS: &str = r#"
uniform vec4 opts;   // x : 0 extraction, 1 réduction, 2 flou ; yz : direction du flou
uniform sampler2D scene;
in vec2 vUv;
out vec4 frag;
void main() {
    vec2 t = 1.0 / vec2(textureSize(scene, 0));
    vec3 c = vec3(0.0);
    if (opts.x > 1.5) {
        for (int i = -6; i <= 6; i++) c += textureLod(scene, vUv + opts.yz * t * float(i), 0.0).rgb * exp(-float(i * i) / 14.0);
        frag = vec4(c / 6.62, 1.0);
        return;
    }
    for (int k = 0; k < 4; k++) {
        vec4 s = textureLod(scene, vUv + t * vec2(k % 2 == 0 ? -1.0 : 1.0, k < 2 ? -1.0 : 1.0), 0.0);
        if (opts.x < 0.5) {
            s.rgb = min(undisplay(s.rgb), vec3(10.0));
            s.rgb *= smoothstep(1.4, 5.0, max(s.r, max(s.g, s.b))) * (s.a > 4000.0 ? 0.35 : 1.0);
        }
        c += s.rgb * 0.25;
    }
    frag = vec4(c, 1.0);
}
"#;

/// Image finale : flou de mouvement, occlusion, lueur.
pub const FINAL_FS: &str = r#"
uniform vec4 opts;       // occlusion, lueur, durée du flou, nombre de voitures
uniform vec4 cars[16];
uniform sampler2D scene;
uniform sampler2D aomap;
uniform sampler2D glowNear;
uniform sampler2D glowFar;
in vec2 vUv;
out vec4 frag;
vec3 worldAt(vec2 uv, float z) { return eye.xyz + mat3(model) * vec3(uv * 2.0 - 1.0, 1.0) * z; }
// Les voitures suivent la caméra : elles restent nettes, et ne bavent pas sur la piste.
bool onCar(vec3 p) {
    for (int i = 0; i < int(opts.w); i++) {
        vec3 d = p - cars[i * 2].xyz;
        vec2 f = cars[i * 2 + 1].xy;
        vec2 q = abs(vec2(dot(d.xz, vec2(f.y, -f.x)), dot(d.xz, f)));
        if (q.x < 1.05 && q.y < 2.45 && d.y > -0.64 && d.y < 1.3) return true;
    }
    return false;
}
void main() {
    vec4 s = textureLod(scene, vUv, 0.0);
    vec3 c = s.rgb;
    if (opts.z > 0.0) {
        vec3 world = worldAt(vUv, s.a);
        vec4 before = mvp * vec4(world, 1.0);
        if (before.w > 0.1 && !onCar(world)) {
            vec2 v = (vUv - (before.xy / before.w * 0.5 + 0.5)) * opts.z;
            v *= min(1.0, 0.035 / max(length(v), 1e-6));
            float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
            float total = 1.0;
            for (int i = 0; i < 9; i++) {
                vec2 uv = clamp(vUv + v * ((float(i) + 0.5 + noise) / 9.0 - 0.5), 0.0, 1.0);
                vec4 q = textureLod(scene, uv, 0.0);
                if (onCar(worldAt(uv, q.a))) continue;
                c += q.rgb;
                total += 1.0;
            }
            c /= total;
        }
    }
    if (opts.x > 0.5) {
        // Le bruit a un motif d'environ 4 x 4 pixels : on le lisse sans franchir les bords
        vec2 t = 1.0 / vec2(textureSize(aomap, 0));
        float sum = 0.0, total = 0.0;
        for (int x = -2; x < 2; x++)
            for (int y = -2; y < 2; y++) {
                vec2 q = textureLod(aomap, vUv + (vec2(x, y) + 0.5) * t, 0.0).rg;
                float w = 1.0 / (0.02 + abs(q.g - s.a) / max(s.a, 0.1));
                sum += q.r * w;
                total += w;
            }
        c *= sum / total;
    }
    if (opts.y > 0.5) {
        vec3 glow = textureLod(glowNear, vUv, 0.0).rgb * 0.10 + textureLod(glowFar, vUv, 0.0).rgb * 0.12;
        c = display(undisplay(c) + glow);
    }
    frag = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"#;

pub fn source(body: &str, lit: bool) -> String {
    format!("{COMMON}{}{body}", if lit { LIGHTING } else { UNDISPLAY })
}
