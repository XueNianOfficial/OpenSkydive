// Optional exact-parent-owned HWND Windows Graphics Capture prototype.
// --probe performs API presence/factory verification ONLY. It never creates
// a capture item, D3D device, frame pool, session or GPU work.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#include <dwmapi.h>
#include <d3d11.h>
#include <dxgi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <io.h>
#include <fcntl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace winrt;
using namespace winrt::Windows::Foundation;
using namespace winrt::Windows::Graphics;
using namespace winrt::Windows::Graphics::Capture;
using namespace winrt::Windows::Graphics::DirectX;
using namespace winrt::Windows::Graphics::DirectX::Direct3D11;
using winrt::Windows::Foundation::Metadata::ApiInformation;
using DxgiAccess = ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;
constexpr int kWidth = 960, kHeight = 624;
constexpr uint64_t kTicksPerSecond = 10000000ULL;
constexpr size_t kMaxLine = 512;
constexpr unsigned kMaxFrames = 16;  // short, bounded prototype session

struct OwnedHandle {
    HANDLE h = nullptr;
    OwnedHandle() = default;
    explicit OwnedHandle(HANDLE x) : h(x) {}
    ~OwnedHandle() { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    OwnedHandle(OwnedHandle const&) = delete;
    OwnedHandle& operator=(OwnedHandle const&) = delete;
    void reset(HANDLE x) {
        if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = x;
    }
    bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
};

[[noreturn]] static void fail(char const* msg) { throw std::runtime_error(msg); }

#ifdef OPENSKYDIVE_WGC_STRICT_QPC_EMISSION
#include "strict_qpc_policy.h"
#endif

static uint64_t qpc100ns() {
    LARGE_INTEGER q{}, f{};
    if (!QueryPerformanceCounter(&q) || !QueryPerformanceFrequency(&f) || q.QuadPart < 0 || f.QuadPart <= 0)
        fail("QPC unavailable");
    uint64_t a = static_cast<uint64_t>(q.QuadPart), b = static_cast<uint64_t>(f.QuadPart);
    // Quotient/remainder avoids multiplying the full QPC value.
    return (a / b) * kTicksPerSecond + ((a % b) * kTicksPerSecond) / b;
}

static uint64_t creation_tick(HANDLE proc) {
    FILETIME c{}, e{}, k{}, u{};
    if (!GetProcessTimes(proc, &c, &e, &k, &u)) fail("Parent creation identity unavailable");
    return (static_cast<uint64_t>(c.dwHighDateTime) << 32) | c.dwLowDateTime;
}

static DWORD actual_parent_pid() {
    OwnedHandle snap(CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0));
    if (!snap.valid()) fail("Parent process snapshot unavailable");
    PROCESSENTRY32W e{}; e.dwSize = sizeof(e);
    if (!Process32FirstW(snap.h, &e)) fail("Parent process enumeration unavailable");
    do {
        if (e.th32ProcessID == GetCurrentProcessId()) return e.th32ParentProcessID;
    } while (Process32NextW(snap.h, &e));
    fail("Cannot prove direct parent");
}

static DWORD input_tick() {
    LASTINPUTINFO info{}; info.cbSize = sizeof(info);
    if (!GetLastInputInfo(&info)) fail("Session input witness unavailable");
    return info.dwTime;
}

static bool held_external() {
    static constexpr int keys[] = {VK_LBUTTON,VK_RBUTTON,VK_MBUTTON,VK_XBUTTON1,VK_XBUTTON2,
        VK_SHIFT,VK_CONTROL,VK_MENU,VK_LWIN,VK_RWIN,VK_LSHIFT,VK_RSHIFT,VK_LCONTROL,
        VK_RCONTROL,VK_LMENU,VK_RMENU};
    for (int k : keys) if ((GetAsyncKeyState(k) & 0x8000) != 0) return true;
    return false;
}

static bool visible_target(HWND h) {
    if (!IsWindow(h) || !IsWindowVisible(h) || IsIconic(h)) return false;
    DWORD cloaked=0;
    HRESULT hr=DwmGetWindowAttribute(h,DWMWA_CLOAKED,&cloaked,sizeof(cloaked));
    return SUCCEEDED(hr) && !cloaked;
}
static bool maybe_visible_foreign(HWND h) {
    if (!IsWindow(h) || !IsWindowVisible(h) || IsIconic(h)) return false;
    DWORD cloaked=0;
    HRESULT hr=DwmGetWindowAttribute(h,DWMWA_CLOAKED,&cloaked,sizeof(cloaked));
    // Unknown visibility of a potentially occluding window is conservative.
    return FAILED(hr) || !cloaked;
}

static bool overlaps(RECT const& a, RECT const& b) {
    return a.left<b.right && a.right>b.left && a.top<b.bottom && a.bottom>b.top;
}

struct ChildCheck { DWORD pid, tid; HWND root; bool ok=true; };
static BOOL CALLBACK check_child(HWND h, LPARAM v) {
    auto& c=*reinterpret_cast<ChildCheck*>(v);
    DWORD pid=0;
    DWORD tid=GetWindowThreadProcessId(h,&pid);
    if (pid!=c.pid || tid!=c.tid || GetAncestor(h,GA_ROOT)!=c.root) {
        c.ok=false; return FALSE;
    }
    return TRUE;
}

struct ZCheck { HWND root; RECT rect; bool found=false, blocked=false; };
static BOOL CALLBACK check_z(HWND h, LPARAM v) {
    auto& c=*reinterpret_cast<ZCheck*>(v);
    if (h==c.root) { c.found=true; return FALSE; }
    if (!maybe_visible_foreign(h)) return TRUE;
    RECT r{};
    // Failure to resolve a visible window before the owned target is unsafe.
    if (!GetWindowRect(h,&r) || overlaps(c.rect,r)) {
        c.blocked=true; return FALSE;
    }
    return TRUE;
}

struct Attestation {
    HWND hwnd{};
    DWORD pid{},tid{},tick{};
    uint64_t created{};
    RECT rect{};
    DPI_AWARENESS_CONTEXT dpi_context{};
    std::string challenge;
    OwnedHandle parent;
    void check() const {
        if (!parent.valid() || WaitForSingleObject(parent.h,0)!=WAIT_TIMEOUT ||
            creation_tick(parent.h)!=created)
            fail("Exact parent process identity changed");
        DWORD p=0;
        DWORD t=GetWindowThreadProcessId(hwnd,&p);
        if (!IsWindow(hwnd) || GetAncestor(hwnd,GA_ROOT)!=hwnd || p!=pid || t!=tid || !visible_target(hwnd))
            fail("Exact owned window identity or visibility changed");
        if (!dpi_context ||
            !AreDpiAwarenessContextsEqual(GetWindowDpiAwarenessContext(hwnd),dpi_context) ||
            !AreDpiAwarenessContextsEqual(GetThreadDpiAwarenessContext(),dpi_context))
            fail("Exact owned window/helper DPI context changed");
        RECT r{},client{}; POINT origin{0,0};
        if (!GetWindowRect(hwnd,&r) || !EqualRect(&r,&rect) ||
            !GetClientRect(hwnd,&client) || !ClientToScreen(hwnd,&origin) ||
            client.right-client.left!=kWidth || client.bottom-client.top!=kHeight ||
            origin.x!=rect.left || origin.y!=rect.top)
            fail("Exact borderless owned client geometry changed");
        if (input_tick()!=tick || held_external()) fail("External input/session changed");
        ChildCheck c{pid,tid,hwnd};
        EnumChildWindows(hwnd,check_child,reinterpret_cast<LPARAM>(&c));
        if (!c.ok) fail("Foreign or unverified child window");
        ZCheck z{hwnd,rect};
        EnumWindows(check_z,reinterpret_cast<LPARAM>(&z));
        if (z.blocked || !z.found) fail("Foreign occlusion or missing exact owned root");
        DWORD p2=0;
        if (GetWindowThreadProcessId(hwnd,&p2)!=tid || p2!=pid ||
            input_tick()!=tick || held_external())
            fail("Ownership/input changed during validation");
    }
};

static bool token_valid(std::string const& x) {
    return x.size()==64 && std::all_of(x.begin(),x.end(),[](char c){
        return (c>='0'&&c<='9')||(c>='a'&&c<='f');
    });
}

static std::string line_bounded() {
    std::string s;
    for (;;) {
        int c=std::cin.get();
        if (c==EOF) {
            if (!s.empty()) fail("Truncated protocol command before newline");
            return s;
        }
        if (c=='\n') return s;
        if (c=='\r') fail("Noncanonical protocol command");
        if (s.size()>=kMaxLine) fail("Protocol line too long");
        s.push_back(static_cast<char>(c));
    }
}

static void attest(Attestation& out,std::string const& line,std::string const& expected_token) {
    std::istringstream in(line);
    std::string op,token,extra;
    uint64_t hwnd64{},created{}; unsigned long pid{},tid{},tick{};
    long x{},y{}; int w{},h{};
    if (!(in>>op>>hwnd64>>pid>>tid>>created>>x>>y>>w>>h>>tick>>token) || in>>extra ||
        op!="ARM" || token!=expected_token || !token_valid(token) ||
        !hwnd64 || !pid || !tid || w!=kWidth || h!=kHeight ||
        x>std::numeric_limits<long>::max()-w || y>std::numeric_limits<long>::max()-h)
        fail("Malformed or unauthorized immutable ARM");
    if (pid!=actual_parent_pid() || pid==GetCurrentProcessId())
        fail("Target must be direct owning parent process");
    DWORD parent_session=0, helper_session=0;
    if (!ProcessIdToSessionId(pid,&parent_session) ||
        !ProcessIdToSessionId(GetCurrentProcessId(),&helper_session) || parent_session!=helper_session)
        fail("Parent/helper session mismatch");
    out.parent.reset(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,FALSE,pid));
    if (!out.parent.valid() || creation_tick(out.parent.h)!=created)
        fail("Parent creation-time identity mismatch");
    out.hwnd=reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd64));
    out.pid=pid;out.tid=tid;out.tick=tick;out.created=created;
    out.rect={x,y,x+w,y+h};out.challenge=token;
    DWORD actual_pid=0;
    if (!IsWindow(out.hwnd)||GetAncestor(out.hwnd,GA_ROOT)!=out.hwnd||
        GetWindowThreadProcessId(out.hwnd,&actual_pid)!=tid||actual_pid!=pid)
        fail("Exact parent root identity mismatch before DPI attestation");
    out.dpi_context=GetWindowDpiAwarenessContext(out.hwnd);
    // Per-helper-thread alignment only; never change parent/system DPI settings.
    // Anything other than an exact per-monitor-aware context fails closed.
    if (!out.dpi_context||GetAwarenessFromDpiAwarenessContext(out.dpi_context)!=DPI_AWARENESS_PER_MONITOR_AWARE||
        !SetThreadDpiAwarenessContext(out.dpi_context)||
        !AreDpiAwarenessContextsEqual(GetThreadDpiAwarenessContext(),out.dpi_context))
        fail("Cannot align helper to exact per-monitor-owned DPI context");
    if (input_tick()!=tick || static_cast<DWORD>(GetTickCount()-tick)<5000 || held_external())
        fail("Parent must attest five seconds of idle released input");
    out.check();
}

static bool probe_api() {
    bool item=ApiInformation::IsTypePresent(L"Windows.Graphics.Capture.GraphicsCaptureItem");
    bool pool=ApiInformation::IsMethodPresent(L"Windows.Graphics.Capture.Direct3D11CaptureFramePool",L"CreateFreeThreaded");
    bool timestamp=ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.Direct3D11CaptureFrame",L"SystemRelativeTime");
    bool cursor=ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.GraphicsCaptureSession",L"IsCursorCaptureEnabled");
    bool interop=false;
    try {
        if (item) {
            // Activation factory/QI only; CreateForWindow is NOT called in probe.
            auto f=get_activation_factory<GraphicsCaptureItem,IGraphicsCaptureItemInterop>();
            interop=static_cast<bool>(f);
        }
    } catch (...) { interop=false; }
    std::cout<<"PROBE "<<item<<" "<<pool<<" "<<timestamp<<" "<<cursor<<" "<<interop<<" "<<qpc100ns()<<"\n"<<std::flush;
    return item&&pool&&timestamp&&cursor&&interop;
}

class OwnedCapture {
    Attestation const& owner;
    GraphicsCaptureItem item{nullptr};
    Direct3D11CaptureFramePool pool{nullptr};
    GraphicsCaptureSession session{nullptr};
    IDirect3DDevice device{nullptr};
    com_ptr<ID3D11Device> d3d;
    com_ptr<ID3D11DeviceContext> context;
    com_ptr<ID3D11Texture2D> staging;
    std::shared_ptr<std::atomic<bool>> closed=std::make_shared<std::atomic<bool>>(false);
    event_token closed_token{};
    bool closed_hook=false;
public:
    explicit OwnedCapture(Attestation const& a):owner(a) {}
    ~OwnedCapture() {
        try { if (item&&closed_hook) item.Closed(closed_token); } catch (...) {}
        try { if (session) session.Close(); } catch (...) {}
        try { if (pool) pool.Close(); } catch (...) {}
    }
    void open() {
        owner.check();
        auto factory=get_activation_factory<GraphicsCaptureItem,IGraphicsCaptureItemInterop>();
        check_hresult(factory->CreateForWindow(owner.hwnd,guid_of<GraphicsCaptureItem>(),put_abi(item)));
        auto size=item.Size();
        if (size.Width!=kWidth||size.Height!=kHeight) fail("WGC item size is not exact owned client");
        auto state=closed;
        closed_token=item.Closed([state](auto const&,auto const&){state->store(true);});
        closed_hook=true;
        owner.check();
        check_hresult(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,
            d3d.put(),nullptr,context.put()));
        auto dxgi=d3d.as<IDXGIDevice>();
        com_ptr<::IInspectable> ins;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgi.get(),ins.put()));
        device=ins.as<IDirect3DDevice>();
        pool=Direct3D11CaptureFramePool::CreateFreeThreaded(device,DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size);
        session=pool.CreateCaptureSession(item);
        if (!ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.GraphicsCaptureSession",L"IsCursorCaptureEnabled"))
            fail("Cannot disable capture cursor on this API");
        session.IsCursorCaptureEnabled(false);
        // Do not change the OS capture border, consent, or any system setting.
        owner.check();
        session.StartCapture();
    }

    std::vector<uint8_t> capture(uint64_t ready,unsigned timeout_ms,uint64_t& stamp,
                                 uint64_t& started,uint64_t& ended) {
        owner.check();
        started=qpc100ns();
#ifdef OPENSKYDIVE_WGC_STRICT_QPC_EMISSION
        if (ready>started || started-ready>3*kTicksPerSecond || timeout_ms<1||timeout_ms>3000)
            fail("Invalid fresh READY time or capture budget");
        uint64_t last_future_stamp=0,last_future_end=0;
        unsigned future_discard_count=0;
#else
        if (ready>started+100000ULL || started-ready>3*kTicksPerSecond || timeout_ms<1||timeout_ms>3000)
            fail("Invalid fresh READY time or capture budget");
#endif
        auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now()<deadline) {
            owner.check();
            if (closed->load()) fail("Owned capture item closed");
            Direct3D11CaptureFrame latest{nullptr};
            // FreeThreaded pool capacity two. Drain a bounded two frames; no backlog.
            for (int i=0;i<2;++i) {
                auto f=pool.TryGetNextFrame();
                if (!f) break;
                if (latest) latest.Close();
                latest=std::move(f);
            }
            if (!latest) {std::this_thread::sleep_for(std::chrono::milliseconds(5));continue;}
            auto ts=latest.SystemRelativeTime().count();
            if (ts<0||static_cast<uint64_t>(ts)<ready) {latest.Close();continue;}
            stamp=static_cast<uint64_t>(ts);
            auto s=latest.ContentSize();
            if (s.Width!=kWidth||s.Height!=kHeight) fail("WGC frame size/geometry changed");
            owner.check();
            auto access=latest.Surface().as<DxgiAccess>();
            com_ptr<ID3D11Texture2D> tex;
            check_hresult(access->GetInterface(__uuidof(ID3D11Texture2D),tex.put_void()));
            D3D11_TEXTURE2D_DESC desc{};tex->GetDesc(&desc);
            if (desc.Width!=kWidth||desc.Height!=kHeight||desc.Format!=DXGI_FORMAT_B8G8R8A8_UNORM ||
                desc.MipLevels!=1||desc.ArraySize!=1||desc.SampleDesc.Count!=1)
                fail("Unexpected exact WGC texture format");
            if (!staging) {
                desc.Usage=D3D11_USAGE_STAGING;desc.BindFlags=0;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
                desc.MiscFlags=0;
                check_hresult(d3d->CreateTexture2D(&desc,nullptr,staging.put()));
            }
            context->CopyResource(staging.get(),tex.get());
            D3D11_MAPPED_SUBRESOURCE map{};
            check_hresult(context->Map(staging.get(),0,D3D11_MAP_READ,0,&map));
            std::vector<uint8_t> rgb;
            try {
                if (!map.pData||map.RowPitch<kWidth*4U) fail("Invalid WGC readback row pitch");
                rgb.resize(static_cast<size_t>(kWidth)*kHeight*3);
                auto pixels=static_cast<uint8_t const*>(map.pData);
                for (int y=0;y<kHeight;++y) for(int x=0;x<kWidth;++x) {
                    auto src=pixels+static_cast<size_t>(y)*map.RowPitch+x*4;
                    auto dst=rgb.data()+(static_cast<size_t>(y)*kWidth+x)*3;
                    dst[0]=src[2];dst[1]=src[1];dst[2]=src[0];
                }
            } catch (...) {context->Unmap(staging.get(),0);throw;}
            context->Unmap(staging.get(),0);
            latest.Close();
            owner.check();
            ended=qpc100ns();
#ifdef OPENSKYDIVE_WGC_STRICT_QPC_EMISSION
            if (ended<started) fail("WGC frame missed capture deadline");
            const bool expired=std::chrono::steady_clock::now()>=deadline;
            const auto decision=wgc_strict_qpc::decide(ready,stamp,started,ended);
            if (decision==wgc_strict_qpc::Decision::frame_after_end) {
                // This RGB candidate has already been read back and its owned
                // frame closed. Never emit it, alter QPC, or wait to relabel end.
                // The same original deadline bounds any next compositor frame.
                last_future_stamp=stamp;last_future_end=ended;++future_discard_count;
                if (expired) break;
                continue;
            }
            if (expired||decision!=wgc_strict_qpc::Decision::accept)
                fail("WGC frame missed capture deadline");
#else
            if (stamp>ended+100000ULL||ended<started||std::chrono::steady_clock::now()>=deadline)
                fail("WGC frame missed capture deadline");
#endif
            return rgb;
        }
#ifdef OPENSKYDIVE_WGC_STRICT_QPC_EMISSION
        if (future_discard_count) {
            throw std::runtime_error(std::string("WGC strict_future_frame_timeout ready=")+std::to_string(ready)+
                " frame="+std::to_string(last_future_stamp)+" begin="+std::to_string(started)+
                " end="+std::to_string(last_future_end)+" discarded="+std::to_string(future_discard_count));
        }
#endif
        fail("No fresh exact-owned WGC frame before deadline");
    }
};

int main(int argc,char** argv) {
    try {
        _setmode(_fileno(stdout),_O_BINARY);
        init_apartment(apartment_type::multi_threaded);
        if (argc==2&&std::string(argv[1])=="--probe") return probe_api()?0:3;
        if (argc!=2||std::string(argv[1])!="--owned-session") fail("Explicit owned session or probe required");
        char env[65]{};
        DWORD env_length=GetEnvironmentVariableA("OPENSKYDIVE_WGC_CHALLENGE",env,sizeof(env));
        if (env_length!=64 || !token_valid(std::string(env,env_length))) fail("Missing private parent challenge");
        std::string token(env,env_length);
        SecureZeroMemory(env,sizeof(env));
        SetEnvironmentVariableA("OPENSKYDIVE_WGC_CHALLENGE",nullptr);
        Attestation owner;attest(owner,line_bounded(),token);
        std::cout<<"ARMED "<<qpc100ns()<<"\n"<<std::flush;
        // No D3D or capture session until a valid explicit CAPTURE command.
        unsigned frame_count=0;
        for (;;) {
            std::string line=line_bounded();
            if (line.empty()) return 0;
            std::istringstream in(line);std::string op,challenge,extra;
            uint64_t ready{};unsigned timeout{};
            if (!(in>>op>>challenge)||challenge!=token) fail("Invalid private command challenge");
            if (op=="CLOSE") {
                if (in>>extra) fail("Malformed CLOSE");
                return 0;
            }
            if (op!="CAPTURE"||!(in>>ready>>timeout)||in>>extra||++frame_count>kMaxFrames)
                fail("Invalid bounded capture command");
            owner.check();
            uint64_t now=qpc100ns();
            if (ready>now || now-ready>3*kTicksPerSecond || timeout<1 || timeout>3000)
                fail("CAPTURE freshness/budget invalid before any session creation");
            auto command_deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout);
            uint64_t stamp=0,started=0,ended=0;
            std::vector<uint8_t> rgb;
            // Prototype keeps no WGC session running between READY requests.
            // This deliberately trades startup latency for bounded ownership.
            {
                OwnedCapture capture(owner);
                capture.open();
                auto budget=std::chrono::duration_cast<std::chrono::milliseconds>(
                    command_deadline-std::chrono::steady_clock::now()).count();
                if (budget<1) fail("WGC session setup missed the READY deadline");
                rgb=capture.capture(ready,static_cast<unsigned>(budget),stamp,started,ended);
            }
            owner.check();
            if (std::chrono::steady_clock::now()>=command_deadline) fail("WGC session teardown missed deadline");
            std::cout<<"FRAME "<<stamp<<" "<<kWidth<<" "<<kHeight<<" "<<rgb.size()<<" "<<started<<" "<<ended<<"\n";
            std::cout.write(reinterpret_cast<char const*>(rgb.data()),static_cast<std::streamsize>(rgb.size()));
            std::cout<<std::flush;
            if (!std::cout) fail("Parent output channel closed");
        }
    } catch (winrt::hresult_error const&) {
        // No system names, user data, or arbitrary window metadata in errors.
        std::cout<<"ERROR WGC API failed\n"<<std::flush;return 4;
    } catch (std::exception const& e) {
        std::cout<<"ERROR "<<e.what()<<"\n"<<std::flush;return 4;
    }
}

