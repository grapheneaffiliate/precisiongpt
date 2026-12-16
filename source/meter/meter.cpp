// PrecisionGPT optional instrumented CPU comparison. Offline. No driver or privileges.
// Reuses the same forward pass as the shipped native completion program.
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#else
#include <sched.h>
#endif
#include <map>
#include <cmath>
#include <set>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <filesystem>
#include <ctime>
#include "input.hpp"
#include "sha.hpp"
#include "panel.hpp"

namespace fs=std::filesystem;
using namespace precision;
using namespace std::chrono;
using I64=int64_t;
static I64 tick(){return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();}
static I64 wall(){
#ifdef _WIN32
    FILETIME t; GetSystemTimePreciseAsFileTime(&t);
    return (I64(t.dwHighDateTime)*4294967296LL+t.dwLowDateTime)/10000-11644473600000LL;
#else
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
#endif
}
static std::string local(I64 ms){
    std::time_t s=ms/1000;
    std::ostringstream o;
    o<<std::put_time(std::localtime(&s),"%Y-%m-%dT%H:%M:%S")<<"."<<std::setfill('0')<<std::setw(3)<<ms%1000;
    return o.str();
}
static fs::path here(const char* binary){
#ifdef _WIN32
    std::wstring s(32768,0);
    auto n=GetModuleFileNameW(nullptr,&s[0],DWORD(s.size()));
    if(n>0&&n<s.size()){s.resize(n);return fs::path(s).parent_path();}
#else
    std::error_code ec;auto p=fs::read_symlink("/proc/self/exe",ec);
    if(!ec)return p.parent_path();
#endif
    return fs::absolute(binary).parent_path();
}
static std::string read_blob(const fs::path& p,uint64_t size){
    need(fs::is_regular_file(p)&&fs::file_size(p)==size,"Missing or unexpected file size for "+p.filename().u8string());
    std::ifstream f(p,std::ios::binary);std::string s(size,0);
    read_exact(f,s.data(),size);
    return s;
}
static std::unique_ptr<Model> load(const std::string& name,const std::string& raw){
    need(sha256(raw.data(),raw.size())==hashes.at(name),"Model verification failed for "+name);
    std::istringstream f(raw,std::ios::in|std::ios::binary);
    return std::make_unique<Model>(f,4);
}
template<class T>static T value(const fs::path& path){
    std::ifstream f(path);T v;
    need(bool(f>>v),"Cannot read "+path.filename().u8string());
    return v;
}
struct Counter {
    fs::path path;
    I64 limit=0;
    double watts=0;
    int package=-1;
    std::vector<int> cores;
    bool active()const{return !path.empty();}
    void prepare(const fs::path& p,double cap){
        if(p.empty()){
            need(cap==0,"Please provide the package counter too");return;
        }
#ifdef _WIN32
        throw std::runtime_error("Direct powercap requires Linux. Windows supports external sensor logs.");
#else
        need(cap>0&&cap<100000,"Supply a positive conservative --max-watts bound below 100000");
        watts=cap;
        path=fs::canonical(p);
        need(path.string().rfind("/sys/",0)==0&&path.filename()=="energy_uj","Choose an actual powercap energy_uj under /sys");
        cpu_set_t mask;CPU_ZERO(&mask);
        need(sched_getaffinity(0,sizeof(mask),&mask)==0,"Cannot read CPU affinity");
        std::set<int> ids;
        for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&mask)){
            auto dir=fs::path("/sys/devices/system/cpu")/("cpu"+std::to_string(i))/"topology";
            int x=value<int>(dir/"physical_package_id");
            if(package<0)package=x;
            need(x==package,"Use four physical cores on one package");
            ids.insert(value<int>(dir/"core_id"));cores.push_back(i);
        }
        need(cores.size()==4&&ids.size()==4,"Pin to four distinct physical cores on one package before running");
        auto dir=path.parent_path();
        need(value<std::string>(dir/"name")=="package-"+std::to_string(package),"Wrong counter domain for pinned CPU");
        limit=value<I64>(dir/"max_energy_range_uj");need(limit>0,"Invalid counter range");
        read();
#endif
    }
    I64 read()const{
        if(!active())return -1;
        I64 n=value<I64>(path);need(0<=n&&n<=limit,"Counter out of bounds");
        return n;
    }
};
struct Sample{
    I64 start,energy,end,utc;
    explicit Sample(const Counter& c){
        start=tick();energy=c.read();end=tick();utc=wall();
    }
    std::string report()const{
        return std::to_string(start)+","+std::to_string(energy)+","+std::to_string(end)+","+std::to_string(utc)+","+local(utc);
    }
};
static I64 diff(const Counter& c,const Sample& a,const Sample& b){
    if(!c.active())return -1;
    I64 e=b.energy-a.energy;if(e<0)e+=c.limit;
    const double upper=c.watts*double(b.end-a.start)/1000.;
    need(e>0&&double(e)<=upper&&upper<.5*double(c.limit),"Counter wrap, zero delta or physical power bound failed");
    return e;
}
static int best(const Vec& x){return int(std::max_element(x.begin(),x.end())-x.begin());}
struct Run{
    double pre_s,dec_s;
    std::string line;
};
static Run run(Model& net,int i,int n,const Counter& c){
    std::vector<int> x(panel[i],panel[i]+64);
    static_assert(sizeof(int)==4);
    std::array<int,32> y{},check{};
    Sample a(c);
    for(int r=0;r<n;r++){
        net.reset();int first=best(net.forward(x));
        need(r==0||first==y[0],"First token changed across phase repeats");y[0]=first;
    }
    Sample b(c);
    for(int r=0;r<n;r++){
        if(r){
            net.pos=64;
            for(auto& kv:net.cache){
                kv.k.resize(64*dim);kv.v.resize(64*dim);
            }
        }
        for(int j=1;j<32;j++)y[j]=best(net.forward({y[j-1]}));
        need(r==0||y==check,"Decode changed across repeats");
        check=y;
    }
    Sample d(c);
    need(a.end<b.start&&b.end<d.start,"Nonpositive time interval");
    auto pre=diff(c,a,b),dec=diff(c,b,d);
    const std::string row=a.report()+","+b.report()+","+d.report()+","+std::to_string(pre)+","+std::to_string(dec)+","+sha256(y.data(),128);
    return {double(b.start-a.end)*1e-9/n,double(d.start-b.end)*1e-9/n,row};
}
static std::string durationText(double sec){
    I64 s=std::max<I64>(1,I64(std::ceil(sec)));
    if(s<60)return std::to_string(s)+" sec";
    return std::to_string(s/60)+" min "+std::to_string(s%60)+" sec";
}
static void help(){
    std::cout<<"PrecisionGPT Field Meter 1 | four-matrix vs four-basis GPT-2\n"
        "  --quick          two-pair equipment check and time estimate\n"
        "  --timing         24 pairs at one request per prompt and model (default)\n"
        "  --logged         timing then 8 repeats per phase for a separate power log\n"
        "  --folder DIR     directory with four .part files (default next to program)\n"
        "  --out DIR        new directory for runs.csv (default next to program)\n"
        "  --repeat N       1..16 repeats, or 2..16 for the longer part of --logged\n"
        "  --energy-uj P --max-watts W   Linux package counter with trusted upper bound\n"
        "No energy estimate comes from speed. Use Results.html for local analysis.\n";
}
static bool ready(){
#ifdef _WIN32
    auto sample=[](uint64_t& idle,uint64_t& total){
        FILETIME a,b,c;
        if(!GetSystemTimes(&a,&b,&c))return false;
        auto ticks=[](const FILETIME& f){return (uint64_t(f.dwHighDateTime)<<32)|f.dwLowDateTime;};
        idle=ticks(a);total=ticks(b)+ticks(c);
        return true;
    };
    for(;;){
        std::cout<<"Checking CPU activity for five seconds. No apps will be changed."<<std::endl;
        uint64_t a,b,c,d;
        if(!sample(a,b))break;
        Sleep(5000);
        if(!sample(c,d)||c<a||d<=b||c-a>d-b)break;
        double busy=100*(1.-double(c-a)/(d-b));
        std::cout<<"Recent CPU activity averaged "<<std::fixed<<std::setprecision(1)<<busy<<"%.\n";
        if(busy<10)return true;
        std::cout<<"Busy PC. Wait for background work to settle. Enter checks again.\n"
            "Type X to exit or C to continue anyway. A busy PC can distort results.\n";
        std::string s;if(!std::getline(std::cin,s)||s=="x"||s=="X")return false;
        if(s=="c"||s=="C")return true;
    }
    std::cout<<"Could not check background load. Verify that the PC is quiet.\n";
#endif
    return true;
}
#ifdef _WIN32
// A temporary stay-awake request only during active work. No persistent settings.
struct Awake {
    bool ok=SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED)!=0;
    ~Awake(){if(ok)SetThreadExecutionState(ES_CONTINUOUS);}
};
#endif
static int execute(int argc,char** argv){
    need(sha256("abc",3)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","Hash self-check failed");
    auto dir=here(argv[0]);
    const bool interactive=argc==1;
    fs::path folder=dir,dest,power;
    double max_watts=0;
    int repeats=0,choices=0;
    bool quick=false,logged=false;
    std::vector<std::string> args(argv,argv+argc);
#ifdef _WIN32
    int m=0;auto wide=CommandLineToArgvW(GetCommandLineW(),&m);
    need(wide&&m==argc,"Windows arguments unavailable");
    for(int j=0;j<argc;j++)args[j]=fs::path(wide[j]).u8string();
    LocalFree(wide);
#endif
    for(int i=1;i<argc;i++){
        auto s=args[i];
        auto more=[&](){need(i+1<argc,"Missing option value");return args[++i];};
        if(s=="--help"||s=="-h"){help();return 0;}
        else if(s=="--quick"){quick=true;++choices;}
        else if(s=="--logged"){logged=true;++choices;}
        else if(s=="--timing"){++choices;}
        else if(s=="--folder")folder=fs::u8path(more());
        else if(s=="--out")dest=fs::u8path(more());
        else if(s=="--energy-uj")power=fs::u8path(more());
        else if(s=="--max-watts"){
            auto str=more();size_t end=0;max_watts=std::stod(str,&end);need(end==str.size(),"Bad power limit");
        }else if(s=="--repeat"){
            auto str=more();size_t end=0;repeats=std::stoi(str,&end);
            need(end==str.size()&&repeats>=1&&repeats<=16,"Use 1 to 16 phase repeats");
        }else throw std::runtime_error("Unknown option. See --help");
    }
    const std::array<std::string,2> labels={"signed","field"};
    std::cout<<"PrecisionGPT Field Meter 1 | GPT-2 small | four CPU threads | AVX2\n"
        "A  signed    Previous four-matrix model\nB  field     New four-basis model\n\n";
    if(interactive){
        std::cout<<"Q  Quick check and time forecast. You can leave your apps open.\n"
            "T  Timing only, 24 pairs. No sensor needed.\n"
            "E  Full Windows test. Includes T and a longer pass for a power log.\n"
            "X  Exit\n\n"
            "Before E, log CPU Package Power [W] at 100 ms in HWiNFO.\n"
            "For T or E, pause busy jobs and let the PC settle. Keep security on.\n"
            "Choose Q, T, E or X and press Enter. Ctrl+C stops a run.\n";
        std::string s;
        if(!std::getline(std::cin,s)||s=="X"||s=="x")return 0;
        if(s=="q"||s=="Q")quick=true;
        else if(s=="e"||s=="E")logged=true;
        else if(s!="t"&&s!="T")throw std::runtime_error("Unknown selection.");
        if(!quick&&!ready())return 0;
    }
    need(choices<=1,"Select one mode");
    if(!repeats)repeats=logged?8:1;
    need(!logged||(repeats>=2&&power.empty()),"Logged runs require at least two repeats and an external log only");
    Counter meter;
    meter.prepare(power,max_watts);
    if(dest.empty())dest=dir/(std::string(quick?"Quick-":logged?"Power-":"Timing-")+std::to_string(wall()));
    need(!fs::exists(dest),"Choose a new output folder");
    for(auto f:{"signed.part","field.part","shared-1.part","shared-2.part"})
        need(fs::is_regular_file(folder/f),"Missing data. Use Extract All on the ZIP and keep all four .part files with the program.");
#ifdef _WIN32
    Awake awake;
    if(!awake.ok)std::cout<<"Keep this PC awake during the test.\n";
#endif
    std::unique_ptr<Model> networks[2];
    std::cout<<"Checking both model digests before warmup..."<<std::endl;
    const size_t bytesPer=205805888;
    I64 setup=tick();
    {
        auto suffix=read_blob(folder/"shared-1.part",78770816);
        suffix+=read_blob(folder/"shared-2.part",78770816);
        for(int b=0;b<2;b++){
            auto raw=read_blob(folder/(labels[b]+".part"),48264256);
            raw+=suffix;
            need(raw.size()==bytesPer,"Bad reconstructed size");
            networks[b]=load(labels[b],raw);
        }
    }
    const double loadSec=(tick()-setup)*1e-9;
    std::cout<<"Both models verified. Warming up..."<<std::endl;
    for(int j=0;j<(quick?1:3);j++)
        for(int b=0;b<2;b++)run(*networks[b],24+j,1,Counter{});
    need(fs::create_directory(dest),"Cannot create new results folder");
    std::ofstream out(dest/"runs.csv",std::ios::binary);
    need(bool(out),"Cannot open results file");
    out<<"version,mode,pair,request,slot,model,sha256,bytes,threads,inputs,generated,repeats,domain,range_uj,max_watts";
    for(int k=0;k<3;k++)out<<",start"<<k<<"_ns,e"<<k<<"_uj,end"<<k<<"_ns,epoch"<<k<<"_ms,local"<<k;
    out<<",prefill_uj,cached_uj,output_sha256,logical_cpu_ids\n";
    const int first[12]={1,0,1,1,0,1,0,0,1,0,0,1};
    const int count=quick?2:24;
    double pairSec=0;
    std::array<std::array<std::string,2>,24> seen{};
    for(int pass=0;pass<(logged?2:1);++pass){
        const int n=logged&&!pass?1:repeats;
        const char* kind=quick?"check":logged?(pass?"long":"single"):"panel";
        std::cout<<(logged?(pass?"Part 2 of 2, power windows. Keep logging.\n":"Part 1 of 2, ordinary requests. Keep logging.\n"):
            quick?"Checking two pairs.\n":"Measuring the panel.\n")<<std::flush;
        double total[2]={0,0};I64 begin=tick();
        for(int j=0;j<count;j++){
            for(int i=0;i<2;i++){
                int b=first[j/2]^(j%2)^i;
                auto result=run(*networks[b],j,n,meter);
                const auto digest=result.line.substr(result.line.size()-64);
                if(!pass)seen[j][b]=digest;
                else need(seen[j][b]==digest,"Output changed between timing and logging passes");
                total[b]+=result.pre_s+result.dec_s;
                out<<"field-1,"<<kind<<",field,"<<j<<","<<i<<","<<labels[b]<<","<<hashes.at(labels[b])<<","<<bytesPer
                   <<",4,64,32,"<<n<<","<<(meter.active()?"package-"+std::to_string(meter.package):"absent")<<","<<meter.limit<<","
                   <<std::setprecision(17)<<meter.watts<<","<<result.line<<",";
                for(size_t l=0;l<meter.cores.size();l++)out<<(l?"+":"")<<meter.cores[l];
                out<<"\n";out.flush();need(bool(out),"Result write failed");
            }
            const int left=count-j-1+(logged&&!pass?count*repeats:0);
            std::cout<<"Completed "<<j+1<<"/"<<count<<" prompt pairs";
            if(left>0&&!quick)std::cout<<"   about "<<durationText((tick()-begin)*1e-9*left/(j+1))<<" left";
            std::cout<<std::endl;
        }
        for(int b=0;b<2;b++)
            std::cout<<labels[b]<<"  "<<std::fixed<<std::setprecision(2)<<32*count/total[b]<<" generated tokens/s including prefill\n";
        if(!pass)pairSec=(total[0]+total[1])/count;
    }
    out.close();need(bool(out),"Final write failed");
    if(logged)std::cout<<"\nDONE. Let HWiNFO log five more seconds, then stop logging.\n";
    std::cout<<"Saved "<<(dest/"runs.csv").u8string()<<"\n"
        <<(meter.active()?"Linux package counter captured.\n":"No direct energy reading. Times alone cannot show joules.\n")
        <<"Open Results.html and select runs.csv."<<(logged?" Add the HWiNFO CSV.":"")<<" Nothing is uploaded.\n";
    if(quick){
        const double overhead=loadSec+
#ifdef _WIN32
            5;
#else
            0;
#endif
        std::cout<<"\nBased on this PC, allow roughly\n"
         <<"  T  timing only    "<<durationText(overhead+27*pairSec)<<"\n"
         <<"  E  full test      "<<durationText(overhead+219*pairSec)<<" (already includes timing)\n"
         <<"These are estimates. Allow extra time for setup, heat and background work.\n"
         <<"The short check supports no speed or energy claim.\n";
    }
    if(repeats>1)std::cout<<"Repeated phases measure throughput. Only ordinary requests measure latency.\n";
    return 0;
}
int precision_main(int argc,char** argv){
    int code=0;
    try{code=execute(argc,argv);}
    catch(const std::exception& e){std::cerr<<"Stopped. "<<e.what()<<"\n";code=1;}
    if(argc==1){std::cout<<"Press Enter to close.\n";std::string s;std::getline(std::cin,s);}
    return code;
}
