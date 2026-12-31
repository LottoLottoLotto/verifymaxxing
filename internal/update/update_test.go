package update

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestAssetNames(t *testing.T) {
	// The names v0.2.0 looks for: renaming one would strand its users.
	for platform, want := range map[string]string{
		"linux/amd64": "vmx-linux-x64", "linux/arm64": "vmx-linux-arm64",
		"darwin/amd64": "vmx-darwin-x64", "darwin/arm64": "vmx-darwin-arm64",
		"windows/amd64": "vmx-windows-x64.exe",
		"windows/arm64": "", "freebsd/amd64": "", "linux/386": "",
	} {
		goos, goarch, _ := strings.Cut(platform, "/")
		if got, err := AssetName(goos, goarch); got != want || (err == nil) != (want != "") {
			t.Errorf("%s: %q, %v", platform, got, err)
		}
	}
}

func TestCompareVersions(t *testing.T) {
	ascending := []string{"0.1.0", "v0.2.0", "0.9.9", "0.10.0", "1.0.0-rc.1", "1.0.0-rc.2", "v1.0.0", "1.0.1"}
	for i, a := range ascending {
		for j, b := range ascending {
			want := 0
			if i < j {
				want = -1
			} else if i > j {
				want = 1
			}
			if got := CompareVersions(a, b); got != want {
				t.Errorf("CompareVersions(%s, %s) = %d", a, b, got)
			}
		}
	}
	if CompareVersions("v1.0.0", "1.0.0") != 0 {
		t.Error("the v matters")
	}
}

func TestChecksumFor(t *testing.T) {
	file := strings.Repeat("a", 64) + "  vmx-linux-x64\n" + strings.Repeat("B", 64) + " *vmx-windows-x64.exe\r\n"
	for name, want := range map[string]string{"vmx-linux-x64": strings.Repeat("a", 64), "vmx-windows-x64.exe": strings.Repeat("b", 64), "vmx-darwin-arm64": ""} {
		if got, err := checksumFor(file, name); got != want || (err == nil) != (want != "") {
			t.Errorf("%s: %q, %v", name, got, err)
		}
	}
}

// github serves a latest release (none when tag is empty) and its files, and records what was asked.
func github(t *testing.T, tag string, files map[string]string) (Env, *[]string) {
	asked := &[]string{}
	handler := func(w http.ResponseWriter, r *http.Request) {
		*asked = append(*asked, r.URL.Path+" "+r.Header.Get("Authorization"))
		if r.URL.Path == "/api/repos/"+Repo+"/releases/latest" && tag != "" {
			fmt.Fprintf(w, `{"tag_name":%q}`, tag)
			return
		}
		name, ok := strings.CutPrefix(r.URL.Path, "/"+Repo+"/releases/download/"+tag+"/")
		if body, listed := files[name]; ok && listed {
			io.WriteString(w, body)
			return
		}
		http.NotFound(w, r)
	}
	server := httptest.NewServer(http.HandlerFunc(handler))
	t.Cleanup(server.Close)
	path := filepath.Join(t.TempDir(), "vmx")
	if err := os.WriteFile(path, []byte("old binary"), 0o755); err != nil {
		t.Fatal(err)
	}
	return Env{GOOS: "linux", GOARCH: "amd64", Path: path, Token: "secret", API: server.URL + "/api", Downloads: server.URL, HTTP: server.Client()}, asked
}

func checksum(content, name string) string {
	return fmt.Sprintf("%x  %s\n", sha256.Sum256([]byte(content)), name)
}

func TestInstall(t *testing.T) {
	const fresh = "new binary"
	for name, c := range map[string]struct {
		goos  string
		files map[string]string
		want  string // the error; empty: replaced
	}{
		"replaces":           {"linux", map[string]string{"vmx-linux-x64": fresh, "checksums.txt": checksum(fresh, "vmx-linux-x64")}, ""},
		"replaces (Windows)": {"windows", map[string]string{"vmx-windows-x64.exe": fresh, "checksums.txt": checksum(fresh, "vmx-windows-x64.exe")}, ""},
		"tampered":           {"linux", map[string]string{"vmx-linux-x64": "tampered", "checksums.txt": checksum(fresh, "vmx-linux-x64")}, "nothing was replaced"},
		"not listed":         {"linux", map[string]string{"vmx-linux-x64": fresh, "checksums.txt": checksum(fresh, "vmx-linux-arm64")}, "lists no vmx-linux-x64"},
		"no checksums":       {"linux", map[string]string{"vmx-linux-x64": fresh}, "HTTP 404"},
		"no binary":          {"linux", map[string]string{"checksums.txt": checksum(fresh, "vmx-linux-x64")}, "HTTP 404"},
	} {
		t.Run(name, func(t *testing.T) {
			env, asked := github(t, "v9.9.9", c.files)
			env.GOOS = c.goos
			plan, err := env.NewPlan(t.Context(), "0.1.0", "", false)
			if err != nil || !plan.Needed || plan.Target != "v9.9.9" {
				t.Fatalf("%+v, %v", plan, err)
			}
			err = env.Install(t.Context(), plan)
			content, _ := os.ReadFile(env.Path)
			if c.want != "" {
				if err == nil || !strings.Contains(err.Error(), c.want) || string(content) != "old binary" {
					t.Errorf("%v, file %q", err, content)
				}
			} else if err != nil || string(content) != fresh {
				t.Errorf("%v, file %q", err, content)
			}
			if info, _ := os.Stat(env.Path); runtime.GOOS != "windows" && info.Mode()&0o111 != 0o111 {
				t.Errorf("mode %v", info.Mode())
			}
			var left []string
			entries, _ := os.ReadDir(filepath.Dir(env.Path))
			for _, entry := range entries {
				left = append(left, entry.Name())
			}
			want := []string{"vmx"}
			if c.goos == "windows" {
				want = []string{"vmx", "vmx.old"}
			}
			if !slices.Equal(left, want) {
				t.Errorf("left behind: %v", left)
			}
			// The token is for the API only.
			for i, request := range *asked {
				if strings.HasSuffix(request, "Bearer secret") != (i == 0) {
					t.Errorf("request %d: %s", i, request)
				}
			}
		})
	}
}

func TestPlan(t *testing.T) {
	env, asked := github(t, "v0.2.0", nil)
	for _, c := range []struct {
		current, version string
		force            bool
		target           string
		needed           bool
	}{
		{"0.1.0", "", false, "v0.2.0", true},
		{"0.2.0", "", false, "v0.2.0", false},
		{"0.3.0", "", false, "v0.2.0", false}, // a newer local build is not downgraded
		{"0.2.0", "", true, "v0.2.0", true},
		{"0.2.0", "0.1.0", false, "v0.1.0", true},
		{"0.2.0", "v0.1.0", false, "v0.1.0", true},
	} {
		plan, err := env.NewPlan(t.Context(), c.current, c.version, c.force)
		if err != nil || plan.Target != c.target || plan.Needed != c.needed {
			t.Errorf("%+v: %+v, %v", c, plan, err)
		}
	}
	if len(*asked) != 4 {
		t.Errorf("a named version needs no lookup: %v", *asked)
	}
	env, _ = github(t, "", nil)
	if _, err := env.NewPlan(t.Context(), "0.1.0", "", false); err == nil || !strings.Contains(err.Error(), "no published release yet") {
		t.Errorf("no release: %v", err)
	}
}

func TestSourceCheckout(t *testing.T) {
	dir := t.TempDir()
	upstream, checkout := filepath.Join(dir, "upstream"), filepath.Join(dir, "checkout")
	git := func(args ...string) {
		t.Helper()
		args = append([]string{"-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false"}, args...)
		if out, err := exec.Command("git", args...).CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	commit := func(says string) {
		t.Helper()
		for name, content := range map[string]string{
			"go.mod":          "module " + module + "\n\ngo 1.26.0\n",
			"cmd/vmx/main.go": fmt.Sprintf("package main\n\nfunc main() { print(%q) }\n", says),
		} {
			path := filepath.Join(upstream, name)
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		git("-C", upstream, "add", "-A")
		git("-C", upstream, "commit", "-q", "-m", says)
	}
	git("init", "-q", upstream)
	commit("one")
	git("clone", "-q", upstream, checkout)

	path := filepath.Join(checkout, "bin", "vmx.exe")
	if got := SourceRoot(path); got != checkout {
		t.Fatalf("SourceRoot = %q, want %q", got, checkout)
	}
	if got := SourceRoot(filepath.Join(dir, "vmx")); got != "" {
		t.Errorf("SourceRoot outside a checkout = %q", got)
	}
	if behind, err := CommitsBehind(t.Context(), checkout); err != nil || behind != 0 {
		t.Errorf("%d behind, %v", behind, err)
	}
	commit("two")
	if behind, err := CommitsBehind(t.Context(), checkout); err != nil || behind != 1 {
		t.Errorf("%d behind, %v", behind, err)
	}
	var log bytes.Buffer
	if err := Source(t.Context(), checkout, path, &log); err != nil {
		t.Fatalf("%v\n%s", err, log.String())
	}
	if out, err := exec.Command(path).CombinedOutput(); err != nil || string(out) != "two" {
		t.Errorf("the rebuilt binary says %q, %v", out, err)
	}
	if behind, err := CommitsBehind(t.Context(), checkout); err != nil || behind != 0 {
		t.Errorf("%d behind after the update, %v", behind, err)
	}

	git("-C", checkout, "remote", "set-url", "origin", filepath.Join(dir, "gone"))
	if _, err := CommitsBehind(t.Context(), checkout); err == nil {
		t.Error("an unreachable upstream counts as up to date")
	}
	if err := Source(t.Context(), checkout, path, &log); err == nil || !strings.Contains(err.Error(), "pull --ff-only failed") {
		t.Errorf("got %v", err)
	}
}
