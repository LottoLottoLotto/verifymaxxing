// Package update replaces a vmx binary with a newer GitHub release (SHA-256 verified), or brings a source
// checkout up to date (git pull, go build).
package update

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

const (
	// Repo is where vmx is released.
	Repo   = "LottoLottoLotto/verifymaxxing"
	module = "github.com/" + Repo
	// maxBinaryBytes: anything larger is not a vmx release (v0.2.0, the largest, bundled a JavaScript
	// runtime and came to about 160 MB).
	maxBinaryBytes = 256 << 20
	maxTextBytes   = 1 << 20
)

// Env is what an update depends on.
type Env struct {
	GOOS, GOARCH string
	// Path is the running vmx binary.
	Path string
	// Token is sent to the GitHub API when not empty (higher rate limit).
	Token string
	// API and Downloads are the GitHub addresses.
	API, Downloads string
	HTTP           *http.Client
}

// DefaultEnv is the environment of the running program.
func DefaultEnv() (Env, error) {
	path := os.Getenv("VMX_UPDATE_TARGET")
	if path == "" {
		var err error
		if path, err = os.Executable(); err != nil {
			return Env{}, err
		}
		// Replace the binary itself, not a link to it.
		if path, err = filepath.EvalSymlinks(path); err != nil {
			return Env{}, err
		}
	}
	return Env{
		GOOS: runtime.GOOS, GOARCH: runtime.GOARCH,
		Path:  path,
		Token: cmp.Or(os.Getenv("GITHUB_TOKEN"), os.Getenv("GH_TOKEN")),
		API:   "https://api.github.com", Downloads: "https://github.com",
		HTTP: http.DefaultClient,
	}, nil
}

// SourceRoot is the vmx source checkout that path lies in, or "" when it lies in none.
func SourceRoot(path string) string {
	for dir := filepath.Dir(path); ; dir = filepath.Dir(dir) {
		if mod, err := os.ReadFile(filepath.Join(dir, "go.mod")); err == nil {
			line, _, _ := strings.Cut(string(mod), "\n")
			if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil && strings.TrimSpace(line) == "module "+module {
				return dir
			}
		}
		if dir == filepath.Dir(dir) {
			return ""
		}
	}
}

// AssetName is the release file for a platform, e.g. vmx-linux-x64 or vmx-windows-x64.exe.
func AssetName(goos, goarch string) (string, error) {
	switch goos + "/" + goarch {
	case "linux/amd64", "darwin/amd64":
		return "vmx-" + goos + "-x64", nil
	case "linux/arm64", "darwin/arm64":
		return "vmx-" + goos + "-arm64", nil
	case "windows/amd64":
		return "vmx-windows-x64.exe", nil
	}
	return "", fmt.Errorf("no vmx release binary is published for %s/%s; install from source instead", goos, goarch)
}

// CompareVersions gives -1, 0 or 1 as version a is older than, equal to or newer than b ("v0.2.0",
// "0.10.1", "1.0.0-rc.1").
func CompareVersions(a, b string) int {
	parse := func(v string) (numbers [3]int, pre string) {
		core, pre, _ := strings.Cut(strings.TrimPrefix(strings.TrimSpace(v), "v"), "-")
		for i, part := range strings.SplitN(core, ".", 3) {
			numbers[i], _ = strconv.Atoi(part)
		}
		return numbers, pre
	}
	x, preX := parse(a)
	y, preY := parse(b)
	for i := range x {
		if x[i] != y[i] {
			return cmp.Compare(x[i], y[i])
		}
	}
	switch {
	case preX == preY:
		return 0
	case preX == "": // a release is newer than its pre-release
		return 1
	case preY == "":
		return -1
	}
	return cmp.Compare(preX, preY)
}

var checksumLine = regexp.MustCompile(`^([0-9a-fA-F]{64})\s+\*?(.+)$`)

// checksumFor is the hex SHA-256 that a sha256sum-style checksums file lists for name.
func checksumFor(checksums, name string) (string, error) {
	for line := range strings.Lines(checksums) {
		if m := checksumLine.FindStringSubmatch(strings.TrimSpace(line)); m != nil && m[2] == name {
			return strings.ToLower(m[1]), nil
		}
	}
	return "", fmt.Errorf("checksums.txt lists no %s", name)
}

type statusError struct {
	url    string
	status int
}

func (e *statusError) Error() string { return fmt.Sprintf("GET %s: HTTP %d", e.url, e.status) }

func (env Env) get(ctx context.Context, url, accept string, limit int64) ([]byte, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	request.Header.Set("Accept", accept)
	request.Header.Set("User-Agent", "vmx-update")
	if env.Token != "" && strings.HasPrefix(url, env.API+"/") {
		request.Header.Set("Authorization", "Bearer "+env.Token)
	}
	response, err := env.HTTP.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode/100 != 2 {
		return nil, &statusError{url, response.StatusCode}
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, limit+1))
	if err != nil {
		return nil, fmt.Errorf("GET %s: %w", url, err)
	}
	if int64(len(body)) > limit {
		return nil, fmt.Errorf("GET %s: more than the expected %d bytes", url, limit)
	}
	return body, nil
}

// latestTag is the tag of the latest release (not a draft or pre-release).
func (env Env) latestTag(ctx context.Context) (string, error) {
	body, err := env.get(ctx, env.API+"/repos/"+Repo+"/releases/latest", "application/vnd.github+json", maxTextBytes)
	var status *statusError
	if errors.As(err, &status) && status.status == http.StatusNotFound {
		return "", fmt.Errorf("%s has no published release yet", Repo)
	}
	if err != nil {
		return "", err
	}
	var release struct {
		Tag string `json:"tag_name"`
	}
	if err := json.Unmarshal(body, &release); err != nil {
		return "", fmt.Errorf("the GitHub API's answer is not a release: %w", err)
	}
	if release.Tag = strings.TrimSpace(release.Tag); release.Tag == "" {
		return "", errors.New("the latest GitHub release has no tag")
	}
	return release.Tag, nil
}

// Plan is a binary update to carry out.
type Plan struct {
	Target string // the release tag
	// Needed: the target is newer than the running version, or was asked for anyway.
	Needed bool
	Path   string // the file that is replaced
	Asset  string
	URL    string // of the release's files, without the last part
}

// NewPlan finds the release to install: version when not empty, otherwise the latest.
func (env Env) NewPlan(ctx context.Context, current, version string, force bool) (Plan, error) {
	asset, err := AssetName(env.GOOS, env.GOARCH)
	if err != nil {
		return Plan{}, err
	}
	target := version
	if target == "" {
		if target, err = env.latestTag(ctx); err != nil {
			return Plan{}, err
		}
	} else if !strings.HasPrefix(target, "v") {
		target = "v" + target
	}
	return Plan{
		Target: target,
		Needed: force || version != "" || CompareVersions(target, current) > 0,
		Path:   env.Path,
		Asset:  asset,
		URL:    env.Downloads + "/" + Repo + "/releases/download/" + target,
	}, nil
}

// Install downloads the plan's binary, checks its SHA-256 against the release's checksums.txt, and puts it
// in place of the running one. Nothing is written until the checksum matches.
func (env Env) Install(ctx context.Context, plan Plan) error {
	checksums, err := env.get(ctx, plan.URL+"/checksums.txt", "text/plain", maxTextBytes)
	if err != nil {
		return err
	}
	want, err := checksumFor(string(checksums), plan.Asset)
	if err != nil {
		return err
	}
	binary, err := env.get(ctx, plan.URL+"/"+plan.Asset, "application/octet-stream", maxBinaryBytes)
	if err != nil {
		return err
	}
	sum := sha256.Sum256(binary)
	if got := hex.EncodeToString(sum[:]); got != want {
		return fmt.Errorf("SHA-256 mismatch for %s: checksums.txt says %s, the download is %s; nothing was replaced", plan.Asset, want, got)
	}

	dir, name := filepath.Split(plan.Path)
	if dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp := filepath.Join(dir, fmt.Sprintf(".%s.update-%d", name, os.Getpid()))
	defer os.Remove(tmp) // gone already once it is renamed
	if err := os.WriteFile(tmp, binary, 0o755); err != nil {
		return err
	}
	if err := os.Chmod(tmp, 0o755); err != nil { // whatever the umask says
		return err
	}
	if env.GOOS != "windows" {
		return os.Rename(tmp, plan.Path) // atomic; the running process keeps its open copy
	}
	// Windows lets a running executable be renamed, not overwritten: move it aside first.
	old := plan.Path + ".old"
	os.Remove(old)
	if err := os.Rename(plan.Path, old); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(tmp, plan.Path); err != nil {
		os.Rename(old, plan.Path)
		return err
	}
	return nil
}

// RemoveOld removes the binary an update on Windows moved aside (best effort: it may still be running).
func RemoveOld() {
	if runtime.GOOS == "windows" {
		if path, err := os.Executable(); err == nil {
			os.Remove(path + ".old")
		}
	}
}

// CommitsBehind fetches and counts the commits a source checkout lacks from its upstream.
func CommitsBehind(ctx context.Context, root string) (int, error) {
	if out, err := exec.CommandContext(ctx, "git", "-C", root, "fetch", "--quiet").CombinedOutput(); err != nil {
		return 0, fmt.Errorf("cannot check %s against its upstream: %w: %s", root, err, strings.TrimSpace(string(out)))
	}
	out, err := exec.CommandContext(ctx, "git", "-C", root, "rev-list", "--count", "HEAD..@{u}").CombinedOutput()
	text := strings.TrimSpace(string(out))
	if err != nil {
		return 0, fmt.Errorf("cannot check %s against its upstream: %w: %s", root, err, text)
	}
	return strconv.Atoi(text)
}

// Source pulls a source checkout and rebuilds the binary at path. The commands and their output go to log.
func Source(ctx context.Context, root, path string, log io.Writer) error {
	for _, args := range [][]string{
		{"git", "-C", root, "pull", "--ff-only"},
		{"go", "build", "-C", root, "-o", path, "./cmd/vmx"},
	} {
		line := strings.Join(args, " ")
		fmt.Fprintf(log, "$ %s\n", line)
		command := exec.CommandContext(ctx, args[0], args[1:]...)
		command.Stdout, command.Stderr = log, log
		if err := command.Run(); err != nil {
			return fmt.Errorf("%s failed: %w", line, err)
		}
	}
	return nil
}
