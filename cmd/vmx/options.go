package main

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// options are parsed command line arguments. The standard flag package is not used because it stops at the
// first positional argument (`vmx compare a.json b.json --json`).
type options struct {
	values      map[string]string
	flags       map[string]bool
	positionals []string
}

// parseOptions reads --name value, --name=value, -o value and -ovalue. named options take a value, flags
// none; allowed is the number of positional arguments the command takes.
func parseOptions(args, named, flags []string, allowed int) (options, error) {
	parsed := options{values: map[string]string{}, flags: map[string]bool{}}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			parsed.positionals = append(parsed.positionals, args[i+1:]...)
			break
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			parsed.positionals = append(parsed.positionals, arg)
			continue
		}
		name, value, hasValue := strings.Cut(strings.TrimPrefix(arg, "--"), "=")
		if !strings.HasPrefix(arg, "--") {
			if arg[1] != 'o' {
				return parsed, usageError("unknown option " + arg)
			}
			name, value, hasValue = "out", arg[2:], len(arg) > 2
		}
		switch {
		case slices.Contains(flags, name):
			if hasValue {
				return parsed, usageError(fmt.Sprintf("--%s takes no value", name))
			}
			parsed.flags[name] = true
		case !slices.Contains(named, name):
			return parsed, usageError("unknown option " + arg)
		default:
			if !hasValue {
				i++
				if i == len(args) {
					return parsed, usageError(fmt.Sprintf("--%s needs a value", name))
				}
				if value = args[i]; len(value) > 1 && value[0] == '-' {
					return parsed, usageError(fmt.Sprintf("--%s needs a value; to give it one that starts with a dash, write --%s=%s", name, name, value))
				}
			}
			parsed.values[name] = value
		}
	}
	if len(parsed.positionals) > allowed {
		return parsed, usageError("unexpected argument " + parsed.positionals[allowed])
	}
	return parsed, nil
}

// number reads a numeric option; nil when it is not given.
func (o options) number(name string, least float64) (*float64, error) {
	text, ok := o.values[name]
	if !ok {
		return nil, nil
	}
	n, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
	if err != nil || math.IsInf(n, 0) || !(n >= least) {
		return nil, usageError(fmt.Sprintf("--%s must be a number of at least %v", name, least))
	}
	return &n, nil
}

// count reads an option that is a whole number of at least 1; 0 when it is not given.
func (o options) count(name string) (int, error) {
	n, err := o.number(name, 1)
	if n == nil {
		return 0, err
	}
	if *n != math.Trunc(*n) || *n > math.MaxInt32 {
		return 0, usageError(fmt.Sprintf("--%s must be a whole number", name))
	}
	return int(*n), nil
}
