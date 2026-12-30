// Reads a VRML mesh, joins equal points, keeps the biggest connected part, thins it by quadric edge collapse. out: verts(float3) normals(from the full mesh) faces
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <queue>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <string>
#include <set>
#include <array>
using namespace std;
struct V{double x,y,z;}; static V operator-(V a,V b){return{a.x-b.x,a.y-b.y,a.z-b.z};} static V operator+(V a,V b){return{a.x+b.x,a.y+b.y,a.z+b.z};} static V operator*(V a,double s){return{a.x*s,a.y*s,a.z*s};}
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;} static V cross(V a,V b){return{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};} static double len(V a){return sqrt(dot(a,a));}
struct Q{double a[10]={0};void add(const Q&o){for(int i=0;i<10;i++)a[i]+=o.a[i];}double at(V v)const{return a[0]*v.x*v.x+2*a[1]*v.x*v.y+2*a[2]*v.x*v.z+2*a[3]*v.x+a[4]*v.y*v.y+2*a[5]*v.y*v.z+2*a[6]*v.y+a[7]*v.z*v.z+2*a[8]*v.z+a[9];}};
int main(int c,char**v){
 FILE*f=fopen(v[1],"rb");fseek(f,0,SEEK_END);size_t n=ftell(f);rewind(f);string s(n,0);fread(&s[0],1,n,f);fclose(f);int want=atoi(v[3]);
 vector<V> p;vector<int> t;const char*q=strstr(s.data(),"point [")+7;char*e;
 for(;;){double x=strtod(q,&e);if(e==q){while(*q==','||isspace(*q))q++;if(*q==']')break;x=strtod(q,&e);if(e==q)break;}q=e;while(*q==','||isspace(*q))q++;double y=strtod(q,&e);q=e;while(*q==','||isspace(*q))q++;double z=strtod(q,&e);q=e;while(*q==','||isspace(*q))q++;p.push_back({x,y,z});if(*q==']')break;}
 q=strstr(q,"coordIndex");q=strchr(q,'[')+1;vector<int> poly;
 for(;;){while(*q==','||isspace(*q))q++;if(*q==']')break;long k=strtol(q,&e,10);if(e==q)break;q=e;if(k<0){for(size_t i=2;i<poly.size();i++){t.push_back(poly[0]);t.push_back(poly[i-1]);t.push_back(poly[i]);}poly.clear();}else poly.push_back(k);}
 fprintf(stderr,"%zu points %zu triangles\n",p.size(),t.size()/3);
 {map<array<double,3>,int> m;vector<int> to(p.size());vector<V> np;for(size_t i=0;i<p.size();i++){auto r=m.insert({{p[i].x,p[i].y,p[i].z},(int)np.size()});if(r.second)np.push_back(p[i]);to[i]=r.first->second;}for(int&i:t)i=to[i];p=np;}
 {vector<int> up(p.size());for(size_t i=0;i<up.size();i++)up[i]=i;auto root=[&](int i){while(up[i]!=i)i=up[i]=up[up[i]];return i;};for(size_t i=0;i<t.size();i+=3){up[root(t[i])]=root(t[i+1]);up[root(t[i])]=root(t[i+2]);}map<int,int> cnt;for(size_t i=0;i<t.size();i+=3)cnt[root(t[i])]++;int best=-1;for(auto&k:cnt)if(best<0||k.second>cnt[best])best=k.first;vector<int> nt;for(size_t i=0;i<t.size();i+=3)if(root(t[i])==best){nt.push_back(t[i]);nt.push_back(t[i+1]);nt.push_back(t[i+2]);}fprintf(stderr,"%zu parts, kept %zu triangles\n",cnt.size(),nt.size()/3);t=nt;}
 size_t N=p.size(),T=t.size()/3;vector<V> nor(N,{0,0,0});vector<Q> qs(N);vector<vector<int>> fs(N);vector<char> live(T,1);
 for(size_t i=0;i<T;i++){V a=p[t[3*i]],b=p[t[3*i+1]],d=p[t[3*i+2]],m=cross(b-a,d-a);double l=len(m);for(int k=0;k<3;k++){nor[t[3*i+k]]=nor[t[3*i+k]]+m;fs[t[3*i+k]].push_back(i);}if(l<1e-12)continue;V u=m*(1/l);double w=-dot(u,a);Q r;double g[4]={u.x,u.y,u.z,w};int o=0;for(int x=0;x<4;x++)for(int y=x;y<4;y++)r.a[o++]=g[x]*g[y]*l;for(int k=0;k<3;k++)qs[t[3*i+k]].add(r);}
 // the open rim keeps its place
 {map<pair<int,int>,int> ed;for(size_t i=0;i<T;i++)for(int k=0;k<3;k++){int a=t[3*i+k],b=t[3*i+(k+1)%3];ed[{min(a,b),max(a,b)}]++;}int rim=0;for(auto&x:ed)if(x.second==1){rim++;for(int w:{x.first.first,x.first.second}){V a=p[w];Q r;double W=0.5;r.a[0]=W;r.a[4]=W;r.a[7]=W;r.a[3]=-W*a.x;r.a[6]=-W*a.y;r.a[8]=-W*a.z;r.a[9]=W*dot(a,a);qs[w].add(r);}}fprintf(stderr,"%d edges at the rim\n",rim);}
 struct E{double c;int a,b,va,vb;V at;bool operator<(const E&o)const{return c>o.c;}};priority_queue<E> h;vector<int> ver(N,0);vector<char> gone(N,0);
 auto push=[&](int a,int b){Q r=qs[a];r.add(qs[b]);V m=(p[a]+p[b])*0.5;V cand[3]={p[a],p[b],m};
   // best point by the 3x3 system
   double A=r.a[0],B=r.a[1],C=r.a[2],D=r.a[4],F=r.a[5],G=r.a[7],x=-r.a[3],y=-r.a[6],z=-r.a[8];double det=A*(D*G-F*F)-B*(B*G-F*C)+C*(B*F-D*C);double best=1e300;V at=m;for(V k:cand){double g=r.at(k);if(g<best){best=g;at=k;}}
   if(fabs(det)>1e-9){V k{(x*(D*G-F*F)-B*(y*G-F*z)+C*(y*F-D*z))/det,(A*(y*G-F*z)-x*(B*G-F*C)+C*(B*z-y*C))/det,(A*(D*z-y*F)-B*(B*z-y*C)+x*(B*F-D*C))/det};if(len(k-m)<2*len(p[a]-p[b])){double g=r.at(k);if(g<best){best=g;at=k;}}}
   h.push({best+1e-4*dot(p[a]-p[b],p[a]-p[b])*0.02,a,b,ver[a],ver[b],at});};
 for(size_t i=0;i<T;i++)for(int k=0;k<3;k++){int a=t[3*i+k],b=t[3*i+(k+1)%3];if(a<b)push(a,b);}
 size_t left=T;
 while((int)left>want&&!h.empty()){E x=h.top();h.pop();if(gone[x.a]||gone[x.b]||ver[x.a]!=x.va||ver[x.b]!=x.vb)continue;
   bool ok=true;for(int s2=0;s2<2&&ok;s2++){int me=s2?x.b:x.a,ot=s2?x.a:x.b;for(int i:fs[me]){if(!live[i])continue;int*k=&t[3*i];if(k[0]==ot||k[1]==ot||k[2]==ot)continue;V a=p[k[0]],b=p[k[1]],d=p[k[2]],n0=cross(b-a,d-a);for(int j=0;j<3;j++)if(k[j]==me)(j==0?a:j==1?b:d)=x.at;V n1=cross(b-a,d-a);if(dot(n0,n1)<0.2*len(n0)*len(n1)||len(n1)<1e-10){ok=false;break;}}}
   if(ok){set<int> na;int common=0;for(int i:fs[x.a])if(live[i])for(int j=0;j<3;j++)na.insert(t[3*i+j]);set<int> nb;for(int i:fs[x.b])if(live[i])for(int j=0;j<3;j++)nb.insert(t[3*i+j]);for(int w:nb)if(w!=x.a&&w!=x.b&&na.count(w))common++;if(common>2)ok=false;}
   if(!ok)continue;
   p[x.a]=x.at;nor[x.a]=nor[x.a]+nor[x.b];qs[x.a].add(qs[x.b]);gone[x.b]=1;ver[x.a]++;
   for(int i:fs[x.b]){if(!live[i])continue;int*k=&t[3*i];if(k[0]==x.a||k[1]==x.a||k[2]==x.a){live[i]=0;left--;}else{for(int j=0;j<3;j++)if(k[j]==x.b)k[j]=x.a;fs[x.a].push_back(i);}}
   vector<int> g;set<int> nb;for(int i:fs[x.a])if(live[i]){g.push_back(i);for(int j=0;j<3;j++)if(t[3*i+j]!=x.a)nb.insert(t[3*i+j]);}fs[x.a]=g;for(int w:nb)push(min(w,x.a),max(w,x.a));}
 vector<int> id(N,-1);vector<float> o;vector<int> tr;for(size_t i=0;i<T;i++)if(live[i])for(int j=0;j<3;j++){int k=t[3*i+j];if(id[k]<0){id[k]=o.size()/6;V m=nor[k];double l=max(1e-12,len(m));for(double g:{p[k].x,p[k].y,p[k].z,m.x/l,m.y/l,m.z/l})o.push_back(g);}tr.push_back(id[k]);}
 f=fopen(v[2],"wb");int a=o.size()/6,b=tr.size()/3;fwrite(&a,4,1,f);fwrite(&b,4,1,f);fwrite(o.data(),4,o.size(),f);fwrite(tr.data(),4,tr.size(),f);fclose(f);fprintf(stderr,"%d points %d triangles left\n",a,b);}
