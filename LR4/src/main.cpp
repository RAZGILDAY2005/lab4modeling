#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using std::vector;

struct Vec3 {
    double x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

static inline double dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline double norm(const Vec3& a) { return std::sqrt(std::max(0.0, dot(a,a))); }
static inline Vec3 normalize(const Vec3& a) {
    double n = norm(a);
    if (n < 1e-12) return {0,0,0};
    return a / n;
}
static inline double clampd(double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); }

struct Color { double r=0,g=0,b=0; };

struct Camera {
    Vec3 position{0, 0, -800};
    Vec3 target{0, 0, 0};
    Vec3 up{0, -1, 0};
    double fovDeg = 45.0;
    string projection = "perspective"; // perspective | orthographic
    double orthoScale = 1.0; // pixels per world unit
};

struct Light {
    Vec3 direction{-0.4, -0.7, -1.0}; // direction of rays (from light toward scene)
    Color color{1.0, 1.0, 1.0};
    double intensity = 1.0;
    Color ambient{0.15, 0.15, 0.18};
};

struct Material {
    Color diffuse{0.72, 0.78, 0.88};
    Color specular{1.0, 1.0, 1.0};
    double shininess = 48.0;   // Phong/Blinn exponent
    double roughness = 0.35;   // Oren-Nayar/Torrance-Sparrow sigma/roughness
    double fresnel = 1.3;      // index-like parameter for Torrance
};

struct Config {
    string inputFile = "DepthMap_4.dat";
    string outputFile = "output/model.obj";
    string outputFormat = "obj";
    string renderFile = "output/render.bmp";
    int renderWidth = 1200;
    int renderHeight = 900;
    string model = "lambert"; // lambert | phong_blinn | oren_nayar | torrance_sparrow | phong
    Camera camera;
    Light light;
    Material material;
};

struct DepthMap {
    int height = 0;
    int width = 0;
    vector<double> data; // row-major H x W
    double at(int r, int c) const { return data[r * width + c]; }
};

struct Vertex {
    Vec3 pos;
    Vec3 normal{0,0,0};
};

struct Triangle {
    int a=0,b=0,c=0;
    Vec3 normal;
};

struct Mesh {
    vector<Vertex> vertices;
    vector<Triangle> triangles;
};
// ---------------------- Minimal JSON reader (enough for config) ----------------------
struct JValue {
    enum Type { NUL, BOOL, NUMBER, STRING, OBJECT, ARRAY } type = NUL;
    bool b = false;
    double num = 0;
    string str;
    std::map<string, JValue> obj;
    vector<JValue> arr;
    const JValue* get(const string& k) const {
        auto it = obj.find(k); return it==obj.end()?nullptr:&it->second;
    }
    bool has(const string& k) const { return obj.count(k)>0; }
};

struct JsonParser {
    const string& s; size_t i=0;
    JsonParser(const string& s_):s(s_){}
    void ws(){ while(i<s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t')) i++; }
    bool consume(char c){ ws(); if(i<s.size() && s[i]==c){i++; return true;} return false; }
    char peek(){ ws(); return i<s.size()?s[i]:'\0'; }
    string parseString(){
        ws(); if(i>=s.size()||s[i]!='"') throw std::runtime_error("JSON: expected string");
        i++; string out;
        while(i<s.size()){
            char c=s[i++];
            if(c=='"') return out;
            if(c=='\\'){
                if(i>=s.size()) break;
                char e=s[i++]; 
                if(e=='"'||e=='\\'||e=='/') out.push_back(e);
                else if(e=='n') out.push_back('\n');
                else if(e=='t') out.push_back('\t');
                else if(e=='r') out.push_back('\r');
                else out.push_back(e);
            } else out.push_back(c);
        }
        throw std::runtime_error("JSON: unterminated string");
    }
    JValue parseValue(){
        ws();
        if(i>=s.size()) throw std::runtime_error("JSON: unexpected end");
        char c=s[i];
        if(c=='"'){ JValue v; v.type=JValue::STRING; v.str=parseString(); return v; }
        if(c=='{') return parseObject();
        if(c=='[') return parseArray();
        if(c=='t'){ if(s.compare(i,4,"true")==0){i+=4; JValue v; v.type=JValue::BOOL; v.b=true; return v;} }
        if(c=='f'){ if(s.compare(i,5,"false")==0){i+=5; JValue v; v.type=JValue::BOOL; v.b=false; return v;} }
        if(c=='n'){ if(s.compare(i,4,"null")==0){i+=4; return JValue();} }
        // number
        size_t j=i; if(j<s.size()&&(s[j]=='-'||s[j]=='+')) j++;
        bool hasDigit=false; while(j<s.size() && isdigit((unsigned char)s[j])){hasDigit=true;j++;}
        if(j<s.size()&&s[j]=='.'){j++; while(j<s.size()&&isdigit((unsigned char)s[j])){hasDigit=true;j++;}}
        if(j<s.size()&&(s[j]=='e'||s[j]=='E')){j++; if(j<s.size()&&(s[j]=='+'||s[j]=='-')) j++; while(j<s.size()&&isdigit((unsigned char)s[j])){hasDigit=true;j++;}}
        if(hasDigit){ JValue v; v.type=JValue::NUMBER; v.num=std::stod(s.substr(i,j-i)); i=j; return v; }
        {
            std::string msg = "JSONPARSE_ERR code=" + std::to_string((int)(unsigned char)c) + " pos=" + std::to_string(i) + " near=[" + s.substr(i>20?i-20:0, 60) + "]";
            throw std::runtime_error(msg);
        }
    }
    JValue parseObject(){
        JValue v; v.type=JValue::OBJECT; consume('{'); ws();
        if(consume('}')) return v;
        while(true){
            string key=parseString(); ws();
            if(!consume(':')) throw std::runtime_error("JSON: expected :");
            v.obj[key]=parseValue(); ws();
            if(consume('}')) break;
            if(!consume(',')) throw std::runtime_error("JSON: expected , or }");
        }
        return v;
    }
    JValue parseArray(){
        JValue v; v.type=JValue::ARRAY; consume('['); ws();
        if(consume(']')) return v;
        while(true){
            v.arr.push_back(parseValue()); ws();
            if(consume(']')) break;
            if(!consume(',')) throw std::runtime_error("JSON: expected , or ]");
        }
        return v;
    }
};

static JValue parseJsonFile(const string& path){
    std::ifstream f(path);
    if(!f) throw std::runtime_error("Cannot open config: " + path);
    std::stringstream ss; ss << f.rdbuf();
    std::string content = ss.str();
    if(content.empty()) throw std::runtime_error("Config file is empty or unreadable: " + path);
    JsonParser p(content);
    JValue v = p.parseValue();
    return v;
}

static string getStr(const JValue& obj, const string& key, const string& def){
    auto p=obj.get(key); if(p && p->type==JValue::STRING) return p->str; return def;
}
static double getNum(const JValue& obj, const string& key, double def){
    auto p=obj.get(key); if(p && p->type==JValue::NUMBER) return p->num; return def;
}
static Vec3 getVec3(const JValue& obj, const string& key, const Vec3& def){
    auto p=obj.get(key);
    if(!p) return def;
    if(p->type==JValue::ARRAY && p->arr.size()==3) {
        return {p->arr[0].num, p->arr[1].num, p->arr[2].num};
    }
    if(p->type==JValue::OBJECT){
        return {getNum(*p,"x",def.x), getNum(*p,"y",def.y), getNum(*p,"z",def.z)};
    }
    return def;
}
static Color getColor(const JValue& obj, const string& key, const Color& def){
    auto p=obj.get(key);
    if(!p) return def;
    if(p->type==JValue::ARRAY && p->arr.size()==3) return {p->arr[0].num,p->arr[1].num,p->arr[2].num};
    if(p->type==JValue::OBJECT) return {getNum(*p,"r",def.r), getNum(*p,"g",def.g), getNum(*p,"b",def.b)};
    return def;
}
// ---------------------- Depth map & mesh ----------------------
static DepthMap loadDepthMap(const string& path){
    std::ifstream f(path, std::ios::binary);
    if(!f) throw std::runtime_error("Cannot open depth map: " + path);
    double h=0,w=0;
    f.read(reinterpret_cast<char*>(&h), sizeof(double));
    f.read(reinterpret_cast<char*>(&w), sizeof(double));
    if(!f) throw std::runtime_error("Depth map header read failed");
    DepthMap dm;
    dm.height = static_cast<int>(h);
    dm.width = static_cast<int>(w);
    if(dm.height <= 0 || dm.width <= 0) throw std::runtime_error("Invalid depth map dimensions");
    size_t count = static_cast<size_t>(dm.height) * static_cast<size_t>(dm.width);
    dm.data.assign(count, 0.0);
    f.read(reinterpret_cast<char*>(dm.data.data()), static_cast<std::streamsize>(count * sizeof(double)));
    if(!f) throw std::runtime_error("Depth map data read failed (unexpected EOF)");
    return dm;
}

static Mesh buildMesh(const DepthMap& dm) {
    Mesh mesh;
    int H=dm.height, W=dm.width;
    vector<int> indexMap(H*W, -1);
    mesh.vertices.clear();
    mesh.vertices.reserve(H*W/2);
    // Center the grid around origin for nicer camera defaults.
    double cx = (W - 1) / 2.0;
    double cy = (H - 1) / 2.0;

    for(int r=0;r<H;r++){
        for(int c=0;c<W;c++){
            double z = dm.at(r,c);
            if(z == 0.0) continue; // background / no object
            int id = (int)mesh.vertices.size();
            indexMap[r*W+c] = id;
            Vertex v;
            v.pos = Vec3((c - cx), (r - cy), z); // x right, y down, z depth
            mesh.vertices.push_back(v);
        }
    }

    auto getId = [&](int r,int c)->int{ return indexMap[r*W+c]; };
    mesh.triangles.clear();
    mesh.triangles.reserve(mesh.vertices.size()*2);
    for(int r=0;r<H-1;r++){
        for(int c=0;c<W-1;c++){
            int i00=getId(r,c), i10=getId(r,c+1), i01=getId(r+1,c), i11=getId(r+1,c+1);
            // two triangles per quad, skip if any vertex missing
            // winding: (i00,i10,i11) and (i00,i11,i01) so normal faces "camera" for our coords
            if(i00>=0 && i10>=0 && i11>=0){
                Triangle t; t.a=i00; t.b=i10; t.c=i11; mesh.triangles.push_back(t);
            }
            if(i00>=0 && i11>=0 && i01>=0){
                Triangle t; t.a=i00; t.b=i11; t.c=i01; mesh.triangles.push_back(t);
            }
        }
    }

    // compute per-face normals then accumulate to vertices
    for(auto& tri : mesh.triangles){
        const Vec3& p0 = mesh.vertices[tri.a].pos;
        const Vec3& p1 = mesh.vertices[tri.b].pos;
        const Vec3& p2 = mesh.vertices[tri.c].pos;
        Vec3 n = cross(p1-p0, p2-p0);
        double ln = norm(n);
        if(ln > 1e-12) n = n / ln; else n = {0,0,0};
        tri.normal = n;
        mesh.vertices[tri.a].normal += n;
        mesh.vertices[tri.b].normal += n;
        mesh.vertices[tri.c].normal += n;
    }
    for(auto& vtx : mesh.vertices){
        double ln = norm(vtx.normal);
        if(ln > 1e-12) vtx.normal = vtx.normal / ln;
        else vtx.normal = {0,0,1};
    }
    return mesh;
}
// ---------------------- Shading models ----------------------
static Color shadeLambert(const Vec3& N, const Vec3& V, const Vec3& LdirToLight, const Light& light, const Material& mat){
    (void)V;
    double NdotL = std::max(0.0, dot(N, LdirToLight));
    Color c;
    c.r = mat.diffuse.r * (light.ambient.r + light.color.r * light.intensity * NdotL);
    c.g = mat.diffuse.g * (light.ambient.g + light.color.g * light.intensity * NdotL);
    c.b = mat.diffuse.b * (light.ambient.b + light.color.b * light.intensity * NdotL);
    return c;
}

static Color shadePhong(const Vec3& N, const Vec3& V, const Vec3& LdirToLight, const Light& light, const Material& mat){
    double NdotL = std::max(0.0, dot(N, LdirToLight));
    // reflect(-L, N) = 2*NdotL*N - L
    Vec3 R = normalize(N * (2.0 * NdotL) - LdirToLight);
    double RdotV = std::max(0.0, dot(R, V));
    double spec = (NdotL > 0.0) ? std::pow(RdotV, mat.shininess) : 0.0;
    Color c;
    c.r = mat.diffuse.r * (light.ambient.r + light.color.r * light.intensity * NdotL) + mat.specular.r * light.color.r * light.intensity * spec;
    c.g = mat.diffuse.g * (light.ambient.g + light.color.g * light.intensity * NdotL) + mat.specular.g * light.color.g * light.intensity * spec;
    c.b = mat.diffuse.b * (light.ambient.b + light.color.b * light.intensity * NdotL) + mat.specular.b * light.color.b * light.intensity * spec;
    return c;
}

static Color shadeBlinnPhong(const Vec3& N, const Vec3& V, const Vec3& LdirToLight, const Light& light, const Material& mat){
    double NdotL = std::max(0.0, dot(N, LdirToLight));
    Vec3 H = normalize(LdirToLight + V);
    double NdotH = std::max(0.0, dot(N, H));
    double spec = (NdotL > 0.0) ? std::pow(NdotH, mat.shininess) : 0.0;
    Color c;
    c.r = mat.diffuse.r * (light.ambient.r + light.color.r * light.intensity * NdotL) + mat.specular.r * light.color.r * light.intensity * spec;
    c.g = mat.diffuse.g * (light.ambient.g + light.color.g * light.intensity * NdotL) + mat.specular.g * light.color.g * light.intensity * spec;
    c.b = mat.diffuse.b * (light.ambient.b + light.color.b * light.intensity * NdotL) + mat.specular.b * light.color.b * light.intensity * spec;
    return c;
}

static Color shadeOrenNayar(const Vec3& N, const Vec3& V, const Vec3& LdirToLight, const Light& light, const Material& mat){
    double NdotL = std::max(0.0, dot(N, LdirToLight));
    double NdotV = std::max(0.0, dot(N, V));
    double thetaI = std::acos(clampd(NdotL, 0.0, 1.0));
    double thetaR = std::acos(clampd(NdotV, 0.0, 1.0));
    double alpha = std::max(thetaI, thetaR);
    double beta  = std::min(thetaI, thetaR);
    // azimuth difference via projection on tangent plane
    Vec3 LI = LdirToLight - N * NdotL;
    Vec3 VI = V - N * NdotV;
    double cosPhiDiff = 0.0;
    double li = norm(LI), vi = norm(VI);
    if(li > 1e-6 && vi > 1e-6) cosPhiDiff = clampd(dot(LI, VI) / (li*vi), -1.0, 1.0);
    double sigma = mat.roughness;
    double sigma2 = sigma * sigma;
    double A = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33));
    double B = 0.45 * (sigma2 / (sigma2 + 0.09));
    double L = NdotL * (A + B * std::max(0.0, cosPhiDiff) * std::sin(alpha) * std::tan(beta));
    Color c;
    c.r = mat.diffuse.r * (light.ambient.r + light.color.r * light.intensity * std::max(0.0, L));
    c.g = mat.diffuse.g * (light.ambient.g + light.color.g * light.intensity * std::max(0.0, L));
    c.b = mat.diffuse.b * (light.ambient.b + light.color.b * light.intensity * std::max(0.0, L));
    return c;
}

static Color shadeTorranceSparrow(const Vec3& N, const Vec3& V, const Vec3& LdirToLight, const Light& light, const Material& mat){
    // Cook-Torrance style (specular) + Lambertian diffuse, which is the common practical
    // implementation of Torrance-Sparrow for graphics.
    double NdotL = std::max(0.0, dot(N, LdirToLight));
    double NdotV = std::max(0.0, dot(N, V));
    Vec3 H = normalize(LdirToLight + V);
    double NdotH = std::max(0.0, dot(N, H));
    double VdotH = std::max(0.0, dot(V, H));

    double m = std::max(0.05, mat.roughness); // roughness (Beckmann)
    double m2 = m*m;
    double cos2 = NdotH*NdotH;
    double tan2 = (1.0 - cos2) / std::max(1e-6, cos2);
    double D = std::exp(-tan2 / m2) / (3.141592653589793 * m2 * cos2 * cos2 + 1e-8);

    // Geometric attenuation
    double G1 = 2.0 * NdotH * NdotV / std::max(1e-6, VdotH);
    double G2 = 2.0 * NdotH * NdotL / std::max(1e-6, VdotH);
    double G = std::min(1.0, std::min(G1, G2));

    // Fresnel (Schlick approximation) using mat.fresnel as F0-ish factor
    double F0 = clampd((mat.fresnel - 1.0) / (mat.fresnel + 1.0), 0.0, 1.0);
    F0 = F0*F0;
    double F = F0 + (1.0 - F0) * std::pow(1.0 - VdotH, 5.0);

    double spec = (NdotL > 0.0 && NdotV > 0.0) ? (D * G * F) / (4.0 * NdotV * NdotL + 1e-6) : 0.0;
    spec = std::max(0.0, spec);

    // Mix diffuse/specular; keep diffuse energy reasonable
    double kd = 0.8;
    double ks = 0.8;
    Color c;
    c.r = mat.diffuse.r * (light.ambient.r + kd * light.color.r * light.intensity * NdotL) + ks * mat.specular.r * light.color.r * light.intensity * spec * NdotL;
    c.g = mat.diffuse.g * (light.ambient.g + kd * light.color.g * light.intensity * NdotL) + ks * mat.specular.g * light.color.g * light.intensity * spec * NdotL;
    c.b = mat.diffuse.b * (light.ambient.b + kd * light.color.b * light.intensity * NdotL) + ks * mat.specular.b * light.color.b * light.intensity * spec * NdotL;
    return c;
}

using ShadeFn = Color(*)(const Vec3&,const Vec3&,const Vec3&,const Light&,const Material&);

static ShadeFn pickModel(const string& name){
    string m = name;
    for(auto& c: m) c = (char)tolower((unsigned char)c);
    if(m=="lambert") return &shadeLambert;
    if(m=="phong") return &shadePhong;
    if(m=="phong_blinn" || m=="blinn" || m=="blinn-phong" || m=="blinn_phong") return &shadeBlinnPhong;
    if(m=="oren_nayar" || m=="oren-nayar" || m=="oren") return &shadeOrenNayar;
    if(m=="torrance_sparrow" || m=="torrance-sparrow" || m=="cook_torrance" || m=="cook-torrance" || m=="torrance") return &shadeTorranceSparrow;
    std::cerr << "Unknown reflection model '"<<name<<"', falling back to lambert\n";
    return &shadeLambert;
}
// ---------------------- Rendering (software rasterizer) ----------------------
struct Framebuffer {
    int w=0,h=0;
    vector<unsigned char> rgb; // 3 bytes per pixel
    vector<double> zbuf;
    Framebuffer(int W,int H):w(W),h(H),rgb(W*H*3, 30), zbuf(W*H, 1e30) {}
    void clear(const Color& bg={0.12,0.12,0.14}){
        unsigned char R=(unsigned char)clampd(bg.r*255,0,255);
        unsigned char G=(unsigned char)clampd(bg.g*255,0,255);
        unsigned char B=(unsigned char)clampd(bg.b*255,0,255);
        for(int i=0;i<w*h;i++){ rgb[i*3]=R; rgb[i*3+1]=G; rgb[i*3+2]=B; zbuf[i]=1e30; }
    }
    inline void setPixel(int x,int y,double z,const Color& c){
        if(x<0||x>=w||y<0||y>=h) return;
        int idx=y*w+x;
        if(z < zbuf[idx]){
            zbuf[idx]=z;
            rgb[idx*3]   = (unsigned char)clampd(c.r*255.0, 0.0, 255.0);
            rgb[idx*3+1] = (unsigned char)clampd(c.g*255.0, 0.0, 255.0);
            rgb[idx*3+2] = (unsigned char)clampd(c.b*255.0, 0.0, 255.0);
        }
    }
};

struct Mat4 {
    double m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    static Mat4 identity(){ return Mat4(); }
};

static Vec3 mulPoint(const Mat4& m, const Vec3& v){
    double x=m.m[0]*v.x+m.m[1]*v.y+m.m[2]*v.z+m.m[3];
    double y=m.m[4]*v.x+m.m[5]*v.y+m.m[6]*v.z+m.m[7];
    double z=m.m[8]*v.x+m.m[9]*v.y+m.m[10]*v.z+m.m[11];
    double w=m.m[12]*v.x+m.m[13]*v.y+m.m[14]*v.z+m.m[15];
    if(std::abs(w)>1e-12){ x/=w; y/=w; z/=w; }
    return {x,y,z};
}

static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up){
    Vec3 f = normalize(target - eye); // forward
    Vec3 s = normalize(cross(f, up)); // right
    Vec3 u = cross(s, f);             // true up
    Mat4 m = Mat4::identity();
    m.m[0]=s.x; m.m[1]=s.y; m.m[2]=s.z; m.m[3]=-dot(s,eye);
    m.m[4]=u.x; m.m[5]=u.y; m.m[6]=u.z; m.m[7]=-dot(u,eye);
    m.m[8]=-f.x;m.m[9]=-f.y;m.m[10]=-f.z;m.m[11]=dot(f,eye);
    m.m[12]=0; m.m[13]=0; m.m[14]=0; m.m[15]=1;
    return m;
}


struct Projected {
    double x,y,z; // screen x,y and depth (camera space z for zbuffer)
    bool behind=false;
};

static void renderMesh(const Mesh& mesh, const Config& cfg, Framebuffer& fb){
    fb.clear();
    // compute bounds for auto camera framing
    Vec3 bmin{1e30,1e30,1e30}, bmax{-1e30,-1e30,-1e30};
    for(const auto& v: mesh.vertices){
        bmin.x=std::min(bmin.x,v.pos.x); bmin.y=std::min(bmin.y,v.pos.y); bmin.z=std::min(bmin.z,v.pos.z);
        bmax.x=std::max(bmax.x,v.pos.x); bmax.y=std::max(bmax.y,v.pos.y); bmax.z=std::max(bmax.z,v.pos.z);
    }
    Vec3 center = (bmin + bmax) * 0.5;
    double extent = std::max({bmax.x-bmin.x, bmax.y-bmin.y, bmax.z-bmin.z, 1.0});

    Camera cam = cfg.camera;
    // If user left default camera position, auto-frame
    if(std::abs(cam.position.x)==0 && std::abs(cam.position.y)==0 && cam.position.z==-800){
        cam.target = center;
        cam.position = {center.x, center.y - extent*0.15, bmin.z - extent*1.6};
    }

    Mat4 view = lookAt(cam.position, cam.target, cam.up);
    double aspect = (double)fb.w / (double)fb.h;

    // light direction: config gives ray direction; we need direction toward light
    Vec3 LdirToLight = normalize(Vec3{-cfg.light.direction.x, -cfg.light.direction.y, -cfg.light.direction.z});
    ShadeFn shade = pickModel(cfg.model);

    // precompute projected vertices
    vector<Projected> proj(mesh.vertices.size());
    vector<Vec3> viewPos(mesh.vertices.size());
    for(size_t i=0;i<mesh.vertices.size();i++){
        Vec3 vp = mulPoint(view, mesh.vertices[i].pos);
        viewPos[i] = vp;
        Projected p;
        p.z = -vp.z; // distance forward
        if(cam.projection == "orthographic"){
            double scale = cam.orthoScale;
            if(scale <= 0) scale = (fb.h * 0.8) / extent;
            p.x = fb.w*0.5 + vp.x * scale;
            p.y = fb.h*0.5 - vp.y * scale;
            p.behind = false;
        } else {
            double f = 1.0 / std::tan((cam.fovDeg * 3.141592653589793 / 180.0) / 2.0);
            double znear = 1.0;
            if(-vp.z < znear){ p.behind = true; proj[i]=p; continue; }
            double xn = (vp.x * f / aspect) / (-vp.z);
            double yn = (vp.y * f) / (-vp.z);
            p.x = (xn + 1.0) * 0.5 * fb.w;
            p.y = (1.0 - (yn + 1.0) * 0.5) * fb.h;
            p.behind = false;
        }
        proj[i]=p;
    }
    auto edge = [](double ax,double ay,double bx,double by,double cx,double cy){
        return (cx-ax)*(by-ay) - (cy-ay)*(bx-ax);
    };

    for(const auto& tri : mesh.triangles){
        const Projected& p0 = proj[tri.a];
        const Projected& p1 = proj[tri.b];
        const Projected& p2 = proj[tri.c];
        if(p0.behind || p1.behind || p2.behind) continue;
        double area = edge(p0.x,p0.y,p1.x,p1.y,p2.x,p2.y);
        if(std::abs(area) < 1e-6) continue;
        // Height field may be observed from either side; shading flips N toward V,
        // so both windings are rasterized (no backface culling).

        int minx = (int)std::floor(std::min({p0.x,p1.x,p2.x}));
        int maxx = (int)std::ceil (std::max({p0.x,p1.x,p2.x}));
        int miny = (int)std::floor(std::min({p0.y,p1.y,p2.y}));
        int maxy = (int)std::ceil (std::max({p0.y,p1.y,p2.y}));
        minx = std::max(0,minx); maxx = std::min(fb.w-1,maxx);
        miny = std::max(0,miny); maxy = std::min(fb.h-1,maxy);

        // compute shading per vertex (Gouraud-ish is possible, but we do per-pixel using interpolated normal)
        const Vec3& n0 = mesh.vertices[tri.a].normal;
        const Vec3& n1 = mesh.vertices[tri.b].normal;
        const Vec3& n2 = mesh.vertices[tri.c].normal;
        const Vec3& w0 = mesh.vertices[tri.a].pos;
        const Vec3& w1 = mesh.vertices[tri.b].pos;
        const Vec3& w2 = mesh.vertices[tri.c].pos;

        for(int y=miny;y<=maxy;y++){
            for(int x=minx;x<=maxx;x++){
                double px = x + 0.5, py = y + 0.5;
                double wgt0 = edge(p1.x,p1.y,p2.x,p2.y,px,py);
                double wgt1 = edge(p2.x,p2.y,p0.x,p0.y,px,py);
                double wgt2 = edge(p0.x,p0.y,p1.x,p1.y,px,py);
                if((wgt0 < 0 || wgt1 < 0 || wgt2 < 0) && (wgt0 > 0 || wgt1 > 0 || wgt2 > 0)) continue;
                wgt0/=area; wgt1/=area; wgt2/=area;
                double depth = wgt0*p0.z + wgt1*p1.z + wgt2*p2.z;
                // interpolate normal and position
                Vec3 N = normalize(n0*wgt0 + n1*wgt1 + n2*wgt2);
                Vec3 P = w0*wgt0 + w1*wgt1 + w2*wgt2;
                Vec3 V = normalize(cam.position - P);
                // ensure normal faces viewer
                if(dot(N,V) < 0) N = N * -1.0;
                Color c = shade(N, V, LdirToLight, cfg.light, cfg.material);
                fb.setPixel(x,y,depth,c);
            }
        }
    }
}
// ---------------------- BMP writer (24-bit) ----------------------
static void writeBMP(const string& path, const Framebuffer& fb){
    std::ofstream f(path, std::ios::binary);
    if(!f) throw std::runtime_error("Cannot write BMP: " + path);
    int w=fb.w, h=fb.h;
    int rowSize = ((w*3 + 3) / 4) * 4;
    int pixelDataSize = rowSize * h;
    int fileSize = 54 + pixelDataSize;
    unsigned char header[54] = {};
    header[0]='B'; header[1]='M';
    auto put32=[&](int off,int v){ header[off]=(unsigned char)(v&0xFF); header[off+1]=(unsigned char)((v>>8)&0xFF); header[off+2]=(unsigned char)((v>>16)&0xFF); header[off+3]=(unsigned char)((v>>24)&0xFF); };
    auto put16=[&](int off,int v){ header[off]=(unsigned char)(v&0xFF); header[off+1]=(unsigned char)((v>>8)&0xFF); };
    put32(2,fileSize);
    put32(10,54);
    put32(14,40); // DIB header size
    put32(18,w);
    put32(22,h); // bottom-up
    put16(26,1);
    put16(28,24);
    put32(30,0); // no compression
    put32(34,pixelDataSize);
    put32(38,2835); put32(42,2835);
    f.write(reinterpret_cast<char*>(header), 54);
    vector<unsigned char> row(rowSize, 0);
    for(int y=0;y<h;y++){
        // BMP bottom-up: row 0 is bottom
        const unsigned char* src = &fb.rgb[(h-1-y) * w * 3];
        for(int x=0;x<w;x++){
            row[x*3+0] = src[x*3+2]; // B
            row[x*3+1] = src[x*3+1]; // G
            row[x*3+2] = src[x*3+0]; // R
        }
        f.write(reinterpret_cast<char*>(row.data()), rowSize);
    }
}
// ---------------------- Exporters ----------------------
static void exportOBJ(const string& path, const Mesh& mesh){
    std::ofstream f(path);
    if(!f) throw std::runtime_error("Cannot write OBJ: " + path);
    f << "# Generated from depth map\n";
    f << "# vertices: " << mesh.vertices.size() << " triangles: " << mesh.triangles.size() << "\n";
    for(const auto& v: mesh.vertices){
        f << "v " << std::setprecision(9) << v.pos.x << " " << v.pos.y << " " << v.pos.z << "\n";
    }
    for(const auto& v: mesh.vertices){
        f << "vn " << std::setprecision(9) << v.normal.x << " " << v.normal.y << " " << v.normal.z << "\n";
    }
    for(const auto& t: mesh.triangles){
        int a=t.a+1,b=t.b+1,c=t.c+1;
        f << "f " << a<<"//"<<a << " " << b<<"//"<<b << " " << c<<"//"<<c << "\n";
    }
}

static void exportSTL(const string& path, const Mesh& mesh){
    std::ofstream f(path);
    if(!f) throw std::runtime_error("Cannot write STL: " + path);
    f << "solid depth_surface\n";
    for(const auto& t: mesh.triangles){
        const Vec3& n = t.normal;
        const Vec3& p0 = mesh.vertices[t.a].pos;
        const Vec3& p1 = mesh.vertices[t.b].pos;
        const Vec3& p2 = mesh.vertices[t.c].pos;
        f << "  facet normal " << n.x << " " << n.y << " " << n.z << "\n";
        f << "    outer loop\n";
        f << "      vertex " << p0.x << " " << p0.y << " " << p0.z << "\n";
        f << "      vertex " << p1.x << " " << p1.y << " " << p1.z << "\n";
        f << "      vertex " << p2.x << " " << p2.y << " " << p2.z << "\n";
        f << "    endloop\n";
        f << "  endfacet\n";
    }
    f << "endsolid depth_surface\n";
}

static void exportPLY(const string& path, const Mesh& mesh){
    std::ofstream f(path);
    if(!f) throw std::runtime_error("Cannot write PLY: " + path);
    f << "ply\nformat ascii 1.0\n";
    f << "element vertex " << mesh.vertices.size() << "\n";
    f << "property float x\nproperty float y\nproperty float z\n";
    f << "property float nx\nproperty float ny\nproperty float nz\n";
    f << "element face " << mesh.triangles.size() << "\n";
    f << "property list uchar int vertex_indices\n";
    f << "end_header\n";
    for(const auto& v: mesh.vertices){
        f << v.pos.x << " " << v.pos.y << " " << v.pos.z << " " << v.normal.x << " " << v.normal.y << " " << v.normal.z << "\n";
    }
    for(const auto& t: mesh.triangles){
        f << "3 " << t.a << " " << t.b << " " << t.c << "\n";
    }
}

static string toLower(string s){ for(auto& c:s) c=(char)tolower((unsigned char)c); return s; }

static void exportMesh(const string& path, const string& format, const Mesh& mesh){
    string fmt = toLower(format);
    if(fmt == "obj") exportOBJ(path, mesh);
    else if(fmt == "stl") exportSTL(path, mesh);
    else if(fmt == "ply") exportPLY(path, mesh);
    else throw std::runtime_error("Unsupported export format: " + format + " (supported: obj, stl, ply)");
}
// ---------------------- Config & main ----------------------
static Config loadConfig(const string& path){
    Config cfg;
    JValue root = parseJsonFile(path);
    if(root.type != JValue::OBJECT) throw std::runtime_error("Config root must be an object");

    if(auto p=root.get("input"); p && p->type==JValue::OBJECT){
        cfg.inputFile = getStr(*p, "file_name", cfg.inputFile);
    }
    if(auto p=root.get("output"); p && p->type==JValue::OBJECT){
        cfg.outputFile = getStr(*p, "file_name", cfg.outputFile);
        cfg.outputFormat = getStr(*p, "format", cfg.outputFormat);
    }
    // allow also top-level convenience keys
    cfg.outputFormat = getStr(root, "output_format", cfg.outputFormat);
    cfg.model = getStr(root, "reflection_model_name", cfg.model);

    if(auto p=root.get("reflection_model"); p && p->type==JValue::OBJECT){
        cfg.model = getStr(*p, "name", cfg.model);
        cfg.material.shininess = getNum(*p, "shininess", cfg.material.shininess);
        cfg.material.roughness = getNum(*p, "roughness", cfg.material.roughness);
        cfg.material.fresnel = getNum(*p, "fresnel", cfg.material.fresnel);
        cfg.material.diffuse = getColor(*p, "diffuse_color", cfg.material.diffuse);
        cfg.material.specular = getColor(*p, "specular_color", cfg.material.specular);
    }
    if(auto p=root.get("light"); p && p->type==JValue::OBJECT){
        cfg.light.direction = getVec3(*p, "direction", cfg.light.direction);
        cfg.light.color = getColor(*p, "color", cfg.light.color);
        cfg.light.intensity = getNum(*p, "intensity", cfg.light.intensity);
        cfg.light.ambient = getColor(*p, "ambient", cfg.light.ambient);
    }
    if(auto p=root.get("camera"); p && p->type==JValue::OBJECT){
        cfg.camera.position = getVec3(*p, "position", cfg.camera.position);
        cfg.camera.target = getVec3(*p, "target", cfg.camera.target);
        cfg.camera.up = getVec3(*p, "up", cfg.camera.up);
        cfg.camera.fovDeg = getNum(*p, "fov", cfg.camera.fovDeg);
        cfg.camera.projection = getStr(*p, "projection", cfg.camera.projection);
        cfg.camera.orthoScale = getNum(*p, "ortho_scale", cfg.camera.orthoScale);
    }
    if(auto p=root.get("render"); p && p->type==JValue::OBJECT){
        cfg.renderFile = getStr(*p, "file_name", cfg.renderFile);
        cfg.renderWidth = (int)getNum(*p, "width", cfg.renderWidth);
        cfg.renderHeight = (int)getNum(*p, "height", cfg.renderHeight);
    }
    return cfg;
}

static void printUsage(){
    std::cout <<
        "LR4 Depth Surface Renderer (variant 4)\n"
        "Usage:\n"
        "  ./lr4_render config.json [model] [output_format] [output_file]\n\n"
        "Arguments override config.json when provided.\n"
        "Models: lambert, phong_blinn, oren_nayar, torrance_sparrow, phong\n"
        "Formats: obj, stl, ply\n";
}

int main(int argc, char** argv){
    try {
        if(argc < 2){
            printUsage();
            return 1;
        }
        string configPath = argv[1];
        Config cfg = loadConfig(configPath);
        if(argc >= 3 && string(argv[2]).size()) cfg.model = argv[2];
        if(argc >= 4 && string(argv[3]).size()) cfg.outputFormat = argv[3];
        if(argc >= 5 && string(argv[4]).size()) cfg.outputFile = argv[4];

        std::cout << "Loading depth map: " << cfg.inputFile << "\n";
        DepthMap dm = loadDepthMap(cfg.inputFile);
        std::cout << "Depth map size: " << dm.width << " x " << dm.height << "\n";

        Mesh mesh = buildMesh(dm);
        std::cout << "Mesh: vertices=" << mesh.vertices.size() << " triangles=" << mesh.triangles.size() << "\n";

        // Render
        std::cout << "Rendering with model: " << cfg.model << "\n";
        Framebuffer fb(cfg.renderWidth, cfg.renderHeight);
        renderMesh(mesh, cfg, fb);
        writeBMP(cfg.renderFile, fb);
        std::cout << "Saved render: " << cfg.renderFile << "\n";

        // Export
        std::cout << "Exporting mesh as " << cfg.outputFormat << ": " << cfg.outputFile << "\n";
        exportMesh(cfg.outputFile, cfg.outputFormat, mesh);
        std::cout << "Done.\n";
        return 0;
    } catch(const std::exception& e){
        std::cerr << "Error: " << e.what() << "\n";
        return 2;
    }
}
