/* A square sheet of foil folded over a poster. Scene units: the package spans
   -1..1. Each flap is a real sheet that rolls around a moving fold line, so the
   finger can pull it any direction and it stays where it is left, like foil. */
const canvas = document.getElementById('foil');
const cue = document.getElementById('cue');
const soundBtn = document.getElementById('sound');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const TIP = 2.24;         // how far a flap's point reaches when laid flat
const R0 = 0.034;         // fold radius around the package
const DIRS = [[0, -1], [-1, 0], [1, 0], [0, 1]]; // last wrapped (top) first
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); };

/* ---------- shaders ---------- */
const NOISE = `
vec2 h2(vec2 p){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)); q+=dot(q,q.yzx+33.33); return fract((q.xx+q.yz)*q.zy); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(h2(i).x,h2(i+vec2(1,0)).x,f.x),mix(h2(i+vec2(0,1)).x,h2(i+vec2(1,1)).x,f.x),f.y); }`;

const QUAD_VS = `#version 300 es
in vec2 p; out vec2 uv; void main(){ uv=p*.5+.5; gl_Position=vec4(p,0.,1.); }`;

// Crumple: dents that meet in sharp creases, at several sizes. RG slope, B height.
const CRUMPLE_FS = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;${NOISE}
float dent(vec2 p, float seed){ vec2 i=floor(p),f=p-i; float m=9.;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 g=vec2(x,y),r=h2(i+g+seed); vec2 d=g+.25+.5*r-f;
    vec2 t=h2(i+g+seed+71.)-.5; m=min(m,dot(d,d)*.72+dot(d,t)*.9+r.y*.30); }
  return m; }
// One run of roughly parallel creases: flat facets, sharp ridges, fading in and out.
float crease(vec2 p,float ang,float f,float seed,float cover){ vec2 d=vec2(cos(ang),sin(ang));
  float x=dot(p,d)*f+(vn(p*f*.42+seed)-.5)*1.7, i=floor(x);
  float m=smoothstep(1.-cover,1.4-cover,vn(p*(.8+f*.12)+seed*1.7));
  return mix(h2(vec2(i,seed)).x,h2(vec2(i+1.,seed)).x,x-i)*2./f*m; }
float H(vec2 p){
  vec2 w=vec2(vn(p*1.6+3.),vn(p*1.6+19.))-.5; p+=w*.3;
  float k=vn(p*1.5+7.);
  float h=dent(p*vec2(1.5,1.8),1.)*.44;
  h+=dent(mat2(.8,.6,-.6,.8)*p*vec2(3.1,4.4),11.)*.15;
  h+=dent(mat2(.6,-.8,.8,.6)*p*vec2(9.,6.5),23.)*.06*smoothstep(.2,.8,k);
  h+=crease(p,.35,1.9,2.,.95)*.46+crease(p,1.95,2.5,5.,.95)*.46;
  h+=crease(p,2.7,3.6,9.,.85)*.44+crease(p,1.15,4.6,13.,.8)*.44;
  h+=crease(p,.02,6.3,17.,.75)*.42+crease(p,1.6,7.9,23.,.7)*.42;
  h+=crease(p,2.25,11.,29.,.6)*.38+crease(p,.8,15.,31.,.55)*.34;
  h+=crease(p,1.4,22.,37.,.45)*.28+crease(p,2.95,29.,41.,.4)*.22;
  return h; }
void main(){ vec2 p=(uv-.5)*4.4; float e=.0035;
  float h=H(p); vec2 g=vec2(H(p+vec2(e,0))-H(p-vec2(e,0)),H(p+vec2(0,e))-H(p-vec2(0,e)))/(2.*e);
  o=vec4(clamp(g/6.+.5,0.,1.),clamp(h,0.,1.),1.); }`;

const SHEET_VS = `#version 300 es
precision highp float;
in vec2 p;                       // flap grid: along 0..1, across -1..1 (base: -1..1 both)
uniform mat4 VP,LP; uniform vec2 u,n; uniform float d,r,lift,open_; uniform bool flap;
uniform sampler2D crumple;
out vec2 q; out vec3 w,N,T; out vec2 nn; out vec4 lp; out float edge;
void main(){
  if(flap){ float a=p.x, l=${(TIP - 1).toFixed(3)}*(1.-a), wd=l-.10*log(1.+exp((l-1.)/.10))+.012*l;
    wd=min(wd,1.)*smoothstep(0.,.02,a)+min(1.,1.-smoothstep(0.,.02,a)); wd+=.007*sin(a*47.+u.x*3.)*sin(a*3.14159);
    wd+=${R0}*(1.-open_)*sin(3.14159*clamp(a*${((TIP - 1) / Math.PI / R0).toFixed(3)},0.,1.));
    q=u*(1.+a*${(TIP - 1).toFixed(3)})+vec2(-u.y,u.x)*p.y*wd; edge=(1.-abs(p.y))*max(wd,.02);
  } else { q=p*1.025; edge=1.; }   // tucked slightly under the flaps so no gap shows at the folds
  float s=dot(q,n)-d, ang=0., along=s;
  if(s>0.){ ang=min(s/r,3.14159265); along=s<3.14159265*r ? r*sin(ang) : 3.14159265*r-s; }
  w=vec3(q+n*(along-s), s>0. ? r*(1.-cos(ang)) : 0.);
  N=vec3(-n*sin(ang),cos(ang)); T=vec3(n*cos(ang),sin(ang)); nn=n;
  float h=textureLod(crumple,q/4.4+.5,2.5).b-.4;
  w+=N*h*mix(.012,.06,open_);
  w.z+=lift*smoothstep(0.,3.14159*r,s);
  lp=LP*vec4(w,1.); gl_Position=VP*vec4(w,1.); }`;

// Depth is packed into plain colour: iOS Safari doesn't reliably compare depth textures.
const COMMON = `
uniform highp sampler2D shade;
float lit(ivec2 t,float z){ return step(z,dot(texelFetch(shade,t,0),vec4(1.,1./255.,1./65025.,0.))); }
float shadow(vec4 lp,float bias){ vec3 c=lp.xyz/lp.w*.5+.5; vec2 t=c.xy*vec2(textureSize(shade,0))-.5,f=fract(t); ivec2 i=ivec2(floor(t));
  float s=0.; for(int y=-1;y<=2;y++)for(int x=-1;x<=2;x++){
    float wx=x==-1?1.-f.x:x==2?f.x:1., wy=y==-1?1.-f.y:y==2?f.y:1.; s+=wx*wy*lit(i+ivec2(x,y),c.z-bias); }
  return s/9.; }`;

const SHEET_FS = `#version 300 es
precision highp float; precision highp int;
in vec2 q; in vec3 w,N,T; in vec2 nn; in vec4 lp; in float edge; out vec4 o;
uniform sampler2D crumple,relief; uniform vec2 u; uniform vec3 eye,L; uniform float d,time,open_,fresh; uniform bool flap;
uniform vec2 sway;
${COMMON}${NOISE}
float box(vec2 p,vec2 c,vec2 b,float rot,float s){ p-=c; float k=cos(rot),m=sin(rot); p=mat2(k,m,-m,k)*p;
  vec2 e=smoothstep(b+s,b-s,abs(p)); return e.x*e.y; }
// The room the foil reflects, in stereographic coordinates around straight up.
vec3 room(vec3 R,float s){ vec2 e=R.xy/(1.05+R.z)+sway; float l=length(e);
  vec3 c=mix(vec3(.42,.43,.44),vec3(.80,.81,.80),smoothstep(-.7,.7,e.y+.35*e.x));
  c*=.62+.62*smoothstep(.25-s,.75+s,vn(e*4.+5.));
  c+=vec3(1.05,1.01,.94)*.95*box(e,vec2(-.26,.34),vec2(.21,.15),.35,.03+s);
  c+=vec3(.90,.98,1.05)*.85*box(e,vec2(.42,.04),vec2(.07,.36),-.25,.03+s);
  c+=vec3(1.,.93,.80)*.45*box(e,vec2(-.12,-.42),vec2(.30,.06),.2,.04+s);
  c-=.26*box(e,vec2(.08,-.13),vec2(.16,.10),.6,.06+s);
  c=mix(c,vec3(.55,.30,.29),smoothstep(.62,1.25,l)*.6);
  return max(c,.03); }
void main(){
  vec3 V=normalize(eye-w); vec3 m=vec3(-nn.y,nn.x,0.);
  vec3 t=texture(crumple,q/4.4+.5).rgb; vec2 g=(t.rg-.5)*6.;
  float s=dot(q,nn)-d;
  // Foil that has been peeled past the fold keeps deeper creases than foil still pressed flat.
  float worked=flap ? mix(1.-smoothstep(-.10,.02,s),1.,open_) : open_;
  g*=mix(.20,.27,worked);
  float bend=exp(-s*s*90.); g+=nn*bend*(vn(q*17.)-.5)*.7*fresh;
  vec2 f=flap ? q-2.*(dot(q,u)-${(1 + R0 * Math.PI / 2).toFixed(4)})*u : q;            // where this point sat on the package
  vec3 rl=texture(relief,f/1.86*vec2(1,-1)+.5).rgb; vec2 rg=(rl.rg-.5)*32.;
  if(abs(f.x)>.92||abs(f.y)>.92) rg=vec2(0);
  if(flap) rg-=2.*dot(rg,u)*u;
  g-=rg*.017*mix(1.,.6,worked)*(flap?1.:.5); g/=1.+.35*length(g);
  if(flap){ float a=dot(q,u)-1.; float c1=a/.012,c2=(a-.075)/.012;
    g+=u*(-c1*exp(-c1*c1)+c2*exp(-c2*c2))*.7*open_; }
  vec3 NN=normalize(N-dot(g,nn)*T-dot(g,m.xy)*m);
  bool inner=dot(N,V)>0.; if(!inner) NN=-NN;
  if(dot(NN,V)<.05) NN=normalize(NN+V*(.06-dot(NN,V)));
  vec3 R=reflect(-V,NN);
  float rough=inner?.13:.02;                          // shiny side out, matte side in
  vec3 c=room(R,rough); if(inner) c=mix(c,room(normalize(R+NN),.3),.35);
  float sh=shadow(lp,.004);
  float ndl=max(dot(NN,L),0.);
  c*=mix(.40,1.,sh)*mix(.74,1.06,smoothstep(.15,.75,inner?1.-t.b:t.b)); c*=.78+.26*ndl;
  float sp=pow(max(dot(NN,normalize(L+V)),0.),inner?60.:420.); c+=vec3(1.,.98,.94)*sp*(inner?.25:1.6)*sh;
  c+=.35*smoothstep(.012,.0,edge)*(flap?1.:0.);
  c=c/(1.+.18*c)*1.12;
  o=vec4(pow(clamp(c,0.,1.),vec3(.92)),1.); }`;

const FLAT_VS = `#version 300 es
in vec2 p; uniform mat4 VP,LP; uniform float size,z; out vec2 uv; out vec3 w; out vec4 lp;
void main(){ uv=p*vec2(.5,-.5)+.5; w=vec3(p*size,z); lp=LP*vec4(w,1.); gl_Position=VP*vec4(w,1.); }`;

const FLAT_FS = `#version 300 es
precision highp float; precision highp int; in vec2 uv; in vec3 w; in vec4 lp; out vec4 o;
uniform sampler2D img; uniform bool table; uniform float sheen;
${COMMON}${NOISE}
void main(){ float sh=1.; vec3 c=lp.xyz/lp.w; if(all(lessThan(abs(c),vec3(.98)))) sh=shadow(lp,.003);
  if(table){ float l=length(w.xy*vec2(1.,.8));
    vec3 g=mix(vec3(.800,.106,.137),vec3(.420,.024,.063),smoothstep(.2,3.3,l));
    float under=smoothstep(.25,-.05,max(abs(w.x),abs(w.y))-1.);
    g*=mix(vec3(.40,.34,.38),vec3(1.),sh); g+=(h2(gl_FragCoord.xy).x-.5)*.018; o=vec4(g,1.);
  } else { vec3 g=texture(img,uv).rgb; g*=mix(vec3(.45,.46,.44),vec3(1.),sh);
    float k=(uv.x+uv.y*.6)-sheen*2.4+.4; g+=vec3(1.,1.,.95)*.30*exp(-k*k*70.); o=vec4(g,1.); } }`;

const DEPTH_FS = `#version 300 es
precision highp float; out vec4 o;
void main(){ vec3 e=fract(gl_FragCoord.z*vec3(1.,255.,65025.)); o=vec4(e.xy-e.yz/255.,e.z,1.); }`;

/* ---------- tiny matrix kit (column major) ---------- */
const mul = (a, b) => { const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o; };
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); };
function look(eye, at) { const z = unit(sub(eye, at)), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
  return { m: new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]), x, y, z }; }

/* ---------- setup ---------- */
const giveUp = () => { document.body.classList.add('flat', 'opened'); };
const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
if (!gl) giveUp(); else start().catch(e => { console.error(e); giveUp(); });

async function start() {
  const ATTR = { p: 0 };
  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, ATTR.p, 'p'); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const loc = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; loc[n] = gl.getUniformLocation(p, n); }
    return { p, loc };
  }
  function grid(nx, ny, x0) {
    const v = [], ix = [];
    for (let y = 0; y <= ny; y++) for (let x = 0; x <= nx; x++) v.push(mix(x0, 1, x / nx), mix(-1, 1, y / ny));
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) { const a = y * (nx + 1) + x; ix.push(a, a + 1, a + nx + 1, a + 1, a + nx + 2, a + nx + 1); }
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(ix), gl.STATIC_DRAW);
    return { vao, n: ix.length };
  }
  const draw = g => { gl.bindVertexArray(g.vao); gl.drawElements(gl.TRIANGLES, g.n, gl.UNSIGNED_SHORT, 0); };
  const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });
  function texture(unit, img, mips) {
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (mips) gl.generateMipmap(gl.TEXTURE_2D);
  }

  const [poster, reliefImg] = await Promise.all([image('inside.webp'), image('relief.png')]);
  const sheetP = program(SHEET_VS, SHEET_FS), sheetD = program(SHEET_VS, DEPTH_FS);
  const flatP = program(FLAT_VS, FLAT_FS), flatD = program(FLAT_VS, DEPTH_FS), crumpleP = program(QUAD_VS, CRUMPLE_FS);
  const flapG = grid(110, 70, 0), baseG = grid(80, 80, -1), quadG = grid(1, 1, -1);

  // crumple map, drawn once on the GPU
  const CS = Math.min(2048, gl.getParameter(gl.MAX_TEXTURE_SIZE));
  const ct = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, ct);
  gl.texStorage2D(gl.TEXTURE_2D, Math.log2(CS) + 1, gl.RGBA8, CS, CS);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  const cf = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, cf);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ct, 0);
  gl.viewport(0, 0, CS, CS); gl.useProgram(crumpleP.p); draw(quadG); gl.generateMipmap(gl.TEXTURE_2D);
  texture(1, reliefImg, true); texture(2, poster, true);

  // shadow map
  const SS = 1024, st = gl.createTexture(); gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, st);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, SS, SS);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const sf = gl.createFramebuffer(), sd = gl.createRenderbuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, sf);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, st, 0);
  gl.bindRenderbuffer(gl.RENDERBUFFER, sd); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, SS, SS);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, sd);
  const L = unit([-0.42, 0.62, 1.0]);
  const lv = look(L.map(v => v * 5), [0, 0, 0]).m, e = 1 / 2.7;
  const LP = mul(new Float32Array([e, 0, 0, 0, 0, e, 0, 0, 0, 0, -.25, 0, 0, 0, -1.25, 1]), lv);

  /* ---------- flaps ---------- */
  const flaps = DIRS.map((u, i) => {
    const T = u.map(v => v * TIP), shut = u.map(v => v * (2 - TIP));
    return { u, T, shut, P: [...shut], V: [0, 0], goal: [...shut], settle: 0, sv: 0, held: false, done: false,
      lift: (3 - i) * .015, A: [u[0] - u[1], u[1] + u[0]], B: [u[0] + u[1], u[1] - u[0]] };
  });
  const span = 2 * (TIP - 1);
  const progress = f => clamp(((f.P[0] - f.shut[0]) * f.u[0] + (f.P[1] - f.shut[1]) * f.u[1]) / span);
  // Foil doesn't stretch: the point can't get further from the hinge ends than it is on the sheet.
  function tether(f, p) {
    const reach = Math.hypot(f.T[0] - f.A[0], f.T[1] - f.A[1]);
    let q = [...p]; const back = q[0] * f.u[0] + q[1] * f.u[1], min = 2 - TIP;
    if (back < min) q = q.map((v, i) => v + f.u[i] * (min - back));
    for (let k = 0; k < 4; k++) for (const h of [f.A, f.B]) {
      const dx = q[0] - h[0], dy = q[1] - h[1], l = Math.hypot(dx, dy);
      if (l > reach) q = [h[0] + dx / l * reach, h[1] + dy / l * reach];
    }
    return q;
  }
  function fold(f) {
    const pr = progress(f), n = unit([f.T[0] - f.P[0] + f.u[0] * .12, f.T[1] - f.P[1] + f.u[1] * .12]);
    let r = mix(R0, .25, smooth(.0, .45, pr) * (1 - .55 * smooth(.6, 1, pr)));
    let d = (dot(f.P, n) + dot(f.T, n) - Math.PI * r) / 2;
    const s = f.settle; r = mix(r, 1.15, s); d = mix(d, dot(f.T, n) - .62, s);
    return { n, r, d: Math.max(d, dot(f.A, n), dot(f.B, n)), pr };
  }

  /* ---------- camera & pointer ---------- */
  let W, H, cam, opened = 0, openT = 0, tilt = [0, 0], tiltTo = [0, 0], stage = 0;
  const wide = () => innerWidth >= 900;
  function resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2); W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); wake();
  }
  function camera() {
    // half-width of the package in px, closed and opened; then where its centre sits on screen
    const shut = Math.min(W * .405, H * .29, 270);
    const posterPx = wide() ? Math.min((W - 520) * .40, H * .40) : Math.min(W * .5 - 18, H * .32);
    const half = mix(shut, posterPx / .93, stage);
    const cx = mix(W / 2, wide() ? (W - 460) / 2 : W / 2, stage);
    const cy = mix(H * .47, wide() ? H / 2 : posterPx + 18, stage);
    const fl = 3.4, dist = fl * H / 2 / half;         // fl = 1/tan(fov/2)
    const lean = mix(.24, 0, stage);
    const ax = tilt[0] * .10 * (1 - stage * .6), ay = -lean + tilt[1] * .08 * (1 - stage * .6);
    const eye = [Math.sin(ax) * dist, Math.sin(ay) * dist, Math.cos(ax) * Math.cos(ay) * dist];
    const v = look(eye, [0, 0, 0]), asp = W / H, near = dist * .4, far = dist * 2;
    const P = new Float32Array([fl / asp, 0, 0, 0, 0, fl, 0, 0, (W / 2 - cx) / (W / 2) , (cy - H / 2) / (H / 2), (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
    cam = { VP: mul(P, v.m), eye, v, fl, asp, cx, cy };
  }
  function toScene(x, y) {
    const { v, fl, eye, cx, cy } = cam, a = (x - cx) / (H / 2) / fl, b = (cy - y) / (H / 2) / fl;
    const D = v.x.map((_, i) => v.x[i] * a + v.y[i] * b - v.z[i]), t = (.06 - eye[2]) / D[2];
    return [eye[0] + D[0] * t, eye[1] + D[1] * t];
  }
  // The flap under the finger, top one first; if the finger is on bare poster, the nearest point.
  function pick(p) {
    const on = (f, q) => { const a = q[0] * f.u[0] + q[1] * f.u[1] - 1, b = Math.abs(q[1] * f.u[0] - q[0] * f.u[1]);
      return a > -.02 && b < Math.min(1, TIP - 1 - a) + .03; };
    const left = flaps.filter(f => !f.done);
    return left.find(f => { const { n, d, r } = fold(f), pn = dot(p, n), k = 2 * (d - pn) + Math.PI * r;
      return on(f, [p[0] + n[0] * k, p[1] + n[1] * k]); })
      || left.sort((a, b) => Math.hypot(p[0] - a.P[0], p[1] - a.P[1]) - Math.hypot(p[0] - b.P[0], p[1] - b.P[1]))[0];
  }
  let grab = null;
  canvas.addEventListener('pointerdown', ev => {
    if (grab || opened) return; audio();
    const p = toScene(ev.clientX, ev.clientY), f = pick(p); if (!f || Math.hypot(...p) > 2.4) return;
    canvas.setPointerCapture(ev.pointerId); f.held = true; f.auto = false;
    grab = { f, id: ev.pointerId, p, from: [...f.P], moved: 0, t: performance.now() }; touched = true; document.body.classList.add('touched'); wake();
  });
  canvas.addEventListener('pointermove', ev => {
    tiltTo = [clamp(ev.clientX / W * 2 - 1, -1, 1), clamp(1 - ev.clientY / H * 2, -1, 1)]; wake();
    if (!grab || ev.pointerId !== grab.id) return;
    const p = toScene(ev.clientX, ev.clientY), dx = p[0] - grab.p[0], dy = p[1] - grab.p[1];
    grab.moved = Math.max(grab.moved, Math.hypot(dx, dy));
    grab.f.goal = tether(grab.f, [grab.from[0] + dx * 1.35, grab.from[1] + dy * 1.35]);
  });
  const release = ev => { if (!grab || ev.pointerId !== grab.id) return;
    const { f, moved, t } = grab; f.held = false; grab = null;
    // a tap opens the flap; a decent pull finishes itself (see step); anything less stays put
    if (ev.type === 'pointerup' && moved < .04 && performance.now() - t < 400) f.auto = true; };
  canvas.addEventListener('pointerup', release); canvas.addEventListener('pointercancel', release);
  cue.addEventListener('click', () => { audio(); touched = true; const f = flaps.find(f => !f.done && !f.auto); if (f) f.auto = true; wake(); });

  /* ---------- crackle ---------- */
  let ac, noise, muted = false, debt = 0;
  function audio() {
    if (ac) { if (ac.state !== 'running') ac.resume(); return; }
    const C = window.AudioContext || window.webkitAudioContext; if (!C) return;
    ac = new C(); noise = ac.createBuffer(1, ac.sampleRate, ac.sampleRate);
    const b = noise.getChannelData(0); for (let i = 0; i < b.length; i++) b[i] = Math.random() * 2 - 1;
  }
  function crackle(amount) {
    if (!ac || muted || ac.state !== 'running') return;
    debt = Math.min(debt + amount, 9);
    while (debt > Math.random() * 1.5 + .3) { debt -= 1;
      const t = ac.currentTime + Math.random() * .03, s = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain();
      const big = Math.random() < .12, len = big ? .05 : .006 + Math.random() * .018;
      s.buffer = noise; f.type = 'bandpass'; f.frequency.value = big ? 1400 + Math.random() * 1500 : 3200 + Math.random() * 6500; f.Q.value = 1.2;
      g.gain.setValueAtTime((big ? .16 : .10) * (.3 + Math.random()), t); g.gain.exponentialRampToValueAtTime(.0004, t + len);
      s.connect(f).connect(g).connect(ac.destination); s.start(t, Math.random() * .9, len + .01); }
  }
  soundBtn.addEventListener('click', () => { muted = !muted; soundBtn.textContent = muted ? 'Sound off' : 'Sound on'; });

  /* ---------- loop ---------- */
  let last = 0, time = 0, touched = false, raf = 0;
  const wake = () => { if (!raf && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); } };
  document.addEventListener('visibilitychange', wake);
  addEventListener('scroll', wake, { passive: true });

  function step(dt) {
    time += dt;
    for (let i = 0; i < 2; i++) tilt[i] += (tiltTo[i] - tilt[i]) * (1 - Math.exp(-dt * 5)) * (calm ? 0 : 1);
    for (const f of flaps) {
      if (touched && !f.held && progress(f) > .4) f.auto = true;
      if (f.auto) { const k = 1 - Math.exp(-dt * 5.5); f.goal = tether(f, f.goal.map((v, i) => v + (f.T[i] * 1.04 - v) * k)); }
      else if (!touched && !calm && f === flaps[0]) {   // the top flap breathes until someone touches it
        const c = (time - 1.1) % 3.4, a = time < 1.1 ? 0 : smooth(0, .5, c) * (1 - smooth(.75, 1.5, c)); f.goal = f.shut.map((v, i) => v + f.u[i] * a * .3); }
      const k = f.held ? 420 : 150, c = 2 * Math.sqrt(k); let sp = 0;
      for (let i = 0; i < 2; i++) { f.V[i] += ((f.goal[i] - f.P[i]) * k - f.V[i] * c) * dt; f.P[i] += f.V[i] * dt; sp += f.V[i] ** 2; }
      f.speed = Math.sqrt(sp); crackle(f.speed * dt * 13);
      if (!f.done && progress(f) > .93) { f.done = true; f.auto = true; if (grab && grab.f === f) { grab = null; f.held = false; }
        if (navigator.userActivation?.hasBeenActive) navigator.vibrate?.(12); if (flaps.every(g => g.done)) finish(); }
      if (f.done) { f.sv += ((1 - f.settle) * 70 - f.sv * 11) * dt; f.settle += f.sv * dt; }
    }
    if (opened) { openT += dt; const s = clamp((openT - .55) / (calm ? .01 : 1.25)); stage = 1 - Math.pow(1 - s, 4); }
  }
  function finish() {
    opened = 1; document.body.classList.add('unwrapped');
    setTimeout(() => { document.body.classList.add('opened'); }, calm ? 0 : 950);
  }

  function uniforms(p, f) {
    const l = p.loc, set = (n, fn, ...a) => l[n] && fn.call(gl, l[n], ...a);
    set('crumple', gl.uniform1i, 0); set('relief', gl.uniform1i, 1); set('img', gl.uniform1i, 2); set('shade', gl.uniform1i, 3);
    set('LP', gl.uniformMatrix4fv, false, LP); set('eye', gl.uniform3fv, cam.eye); set('L', gl.uniform3fv, L); set('time', gl.uniform1f, time);
    const dr = calm ? 0 : 1;
    set('sway', gl.uniform2f, Math.sin(time * .5) * .05 * dr + tilt[0] * .16, Math.cos(time * .37) * .04 * dr + tilt[1] * .14);
  }
  function scene(sheet, flat, VP) {
    gl.useProgram(flat.p); uniforms(flat); gl.uniformMatrix4fv(flat.loc.VP, false, VP);
    const quad = (size, z, table) => { gl.uniform1f(flat.loc.size, size); gl.uniform1f(flat.loc.z, z); if (flat.loc.table) gl.uniform1i(flat.loc.table, table); draw(quadG); };
    if (flat === flatP) { gl.uniform1f(flat.loc.sheen, opened ? clamp((openT - .7) / 1.4) : 0); quad(14, -.03, 1); }
    quad(.93, .035 + .09 * stage, 0);
    gl.useProgram(sheet.p); uniforms(sheet); gl.uniformMatrix4fv(sheet.loc.VP, false, VP);
    const l = sheet.loc, one = (f, k, g) => {
      gl.uniform1i(l.flap, f ? 1 : 0); gl.uniform2fv(l.u, f ? f.u : [1, 0]); gl.uniform2fv(l.n, k.n); gl.uniform1f(l.d, k.d); gl.uniform1f(l.r, k.r);
      gl.uniform1f(l.lift, f ? f.lift * (1 - smooth(0, .3, k.pr)) : 0); gl.uniform1f(l.open_, f ? f.settle : stage * .6);
      if (l.fresh) gl.uniform1f(l.fresh, f ? smooth(.02, .2, k.pr) : 0); draw(g); };
    one(null, { n: [1, 0], d: 99, r: 1 }, baseG);
    for (const f of flaps) one(f, fold(f), flapG);
  }
  function render() {
    camera(); gl.enable(gl.DEPTH_TEST);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, sf); gl.viewport(0, 0, SS, SS); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2); scene(sheetD, flatD, LP); gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.bindTexture(gl.TEXTURE_2D, st);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(.6, .06, .1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    scene(sheetP, flatP, cam.VP);
  }
  function frame(now) {
    raf = 0; let dt = Math.min((now - last) / 1000, .1); last = now;
    for (; dt > 0; dt -= 1 / 120) step(Math.min(dt, 1 / 120));
    render();
    const covered = !wide() && scrollY > H * .9, still = calm && !grab && flaps.every(f => f.speed < .002) && (!opened || openT > 3);
    if (!document.hidden && !covered && !still) raf = requestAnimationFrame(frame);
  }
  canvas.addEventListener('webglcontextlost', giveUp);
  new ResizeObserver(resize).observe(canvas); resize();
  document.body.classList.add('ready');
  if (['localhost', '127.0.0.1'].includes(location.hostname)) window.__foil = { flaps, step, render, fold, get stage() { return stage; }, progress, hold() { cancelAnimationFrame(raf); raf = 1; } };
}
