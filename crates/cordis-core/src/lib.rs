#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::any::Any;
use core::cell::RefCell;

pub type FiberId = u64;

/// Reversible LIFO effect handle (CORDIS time-composability).
pub struct Disposer {
    f: Option<Box<dyn FnOnce()>>,
}

impl Disposer {
    #[must_use]
    pub fn new(f: impl FnOnce() + 'static) -> Self {
        Self {
            f: Some(Box::new(f)),
        }
    }

    pub fn dispose(mut self) {
        if let Some(f) = self.f.take() {
            f();
        }
    }
}

/// CORDIS Fiber lifecycle states (`Pending -> Loading -> Active -> Unloading -> Disposed | Failed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiberState {
    Pending,
    Loading,
    Active,
    Unloading,
    Disposed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    MissingService(String),
    DuplicateService(String),
    WrongState(FiberId, FiberState),
    Plugin(String),
    ConvergenceLimit,
}

struct ContextInner {
    scope: String,
    parent: Option<Rc<RefCell<ContextInner>>>,
    services: BTreeMap<String, Box<dyn Any>>,
}

/// Hierarchical, zero-unsafe, scoped CORDIS `Context` tree.
#[derive(Clone)]
pub struct Context {
    inner: Rc<RefCell<ContextInner>>,
}

impl Default for Context {
    fn default() -> Self {
        Self::root()
    }
}

impl Context {
    #[must_use]
    pub fn root() -> Self {
        Self {
            inner: Rc::new(RefCell::new(ContextInner {
                scope: String::from("root"),
                parent: None,
                services: BTreeMap::new(),
            })),
        }
    }

    /// Create an isolated child scope that can read parent services while keeping its own writes private.
    #[must_use]
    pub fn isolate(&self, label: &str) -> Self {
        Self {
            inner: Rc::new(RefCell::new(ContextInner {
                scope: label.to_string(),
                parent: Some(Rc::clone(&self.inner)),
                services: BTreeMap::new(),
            })),
        }
    }

    #[must_use]
    pub fn scope_name(&self) -> String {
        self.inner.borrow().scope.clone()
    }

    /// Register a typed service; returns a `Disposer` that removes the service when disposed.
    pub fn provide<T: 'static>(&self, name: &str, value: T) -> Result<Disposer, KernelError> {
        let key = name.to_string();
        {
            let mut inner = self.inner.borrow_mut();
            if inner.services.contains_key(&key) {
                return Err(KernelError::DuplicateService(key));
            }
            inner.services.insert(key.clone(), Box::new(value));
        }
        let target = Rc::clone(&self.inner);
        Ok(Disposer::new(move || {
            target.borrow_mut().services.remove(&key);
        }))
    }

    /// Check whether a service exists in this scope or any ancestor scope.
    #[must_use]
    pub fn has_service(&self, name: &str) -> bool {
        let mut cur = Some(Rc::clone(&self.inner));
        while let Some(node) = cur {
            let borrow = node.borrow();
            if borrow.services.contains_key(name) {
                return true;
            }
            cur = borrow.parent.as_ref().map(Rc::clone);
        }
        false
    }

    /// Safe typed read access to a provided service (zero `unsafe`).
    pub fn with_service<T: 'static, R>(
        &self,
        name: &str,
        f: impl FnOnce(&T) -> R,
    ) -> Result<R, KernelError> {
        let mut cur = Some(Rc::clone(&self.inner));
        while let Some(node) = cur {
            let borrow = node.borrow();
            if let Some(boxed) = borrow.services.get(name) {
                if let Some(typed) = boxed.downcast_ref::<T>() {
                    return Ok(f(typed));
                }
                return Err(KernelError::MissingService(name.to_string()));
            }
            cur = borrow.parent.as_ref().map(Rc::clone);
        }
        Err(KernelError::MissingService(name.to_string()))
    }

    /// Register a reversible side effect (returned `Disposer` runs LIFO on unload/rollback).
    #[must_use]
    pub fn effect(&self, on_dispose: impl FnOnce() + 'static) -> Disposer {
        Disposer::new(on_dispose)
    }
}

/// Plugin activation closure: receives a scoped `Context` and effect collector, returns `Ok(())` or rolls back.
pub type PluginLoader = Box<dyn FnMut(&Context, &mut Vec<Disposer>) -> Result<(), KernelError>>;

pub struct Fiber {
    pub id: FiberId,
    pub name: String,
    pub state: FiberState,
    pub inject: Vec<String>,
    pub provides: Vec<String>,
    pub effects: Vec<Disposer>,
    pub ctx: Context,
    loader: PluginLoader,
}

/// Bare-metal cooperative CORDIS Lifecycle Kernel (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`).
pub struct Kernel {
    root_ctx: Context,
    fibers: BTreeMap<FiberId, Fiber>,
    next_id: FiberId,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::new(Context::root())
    }
}

impl Kernel {
    #[must_use]
    pub fn new(root_ctx: Context) -> Self {
        Self {
            root_ctx,
            fibers: BTreeMap::new(),
            next_id: 1,
        }
    }

    #[must_use]
    pub fn root_ctx(&self) -> &Context {
        &self.root_ctx
    }

    /// Register a plugin fiber declaring its required `inject` coeffects and `provides` names.
    pub fn register_plugin(
        &mut self,
        name: &str,
        inject: &[&str],
        provides: &[&str],
        isolated: bool,
        loader: impl FnMut(&Context, &mut Vec<Disposer>) -> Result<(), KernelError> + 'static,
    ) -> FiberId {
        let id = self.next_id;
        self.next_id += 1;
        let ctx = if isolated {
            self.root_ctx.isolate(name)
        } else {
            self.root_ctx.clone()
        };
        self.fibers.insert(
            id,
            Fiber {
                id,
                name: name.to_string(),
                state: FiberState::Pending,
                inject: inject.iter().map(|s| (*s).to_string()).collect(),
                provides: provides.iter().map(|s| (*s).to_string()).collect(),
                effects: Vec::new(),
                ctx,
                loader: Box::new(loader),
            },
        );
        id
    }

    #[must_use]
    pub fn state(&self, id: FiberId) -> Option<FiberState> {
        self.fibers.get(&id).map(|f| f.state)
    }

    /// Execute one cooperative convergence tick:
    /// - `Active` fibers whose `inject` dependencies disappeared cascade back to `Pending` (LIFO unload).
    /// - `Pending` fibers whose `inject` dependencies are all present transition `Pending -> Loading -> Active`,
    ///   or roll back all collected `Disposer`s LIFO on error and transition to `Failed`.
    pub fn tick(&mut self) -> Result<usize, KernelError> {
        let mut transitions = 0usize;
        let ids: Vec<FiberId> = self.fibers.keys().copied().collect();

        // Pass 1: cascade Active -> Pending if any required inject service disappeared.
        for &id in &ids {
            if let Some(f) = self.fibers.get_mut(&id) {
                if f.state == FiberState::Active {
                    let all_present = f.inject.iter().all(|dep| f.ctx.has_service(dep));
                    if !all_present {
                        f.state = FiberState::Unloading;
                        for d in f.effects.drain(..).rev() {
                            d.dispose();
                        }
                        f.state = FiberState::Pending;
                        transitions += 1;
                    }
                }
            }
        }

        // Pass 2: activate Pending fibers whose inject dependencies are satisfied.
        for &id in &ids {
            if let Some(f) = self.fibers.get_mut(&id) {
                if f.state != FiberState::Pending {
                    continue;
                }
                let ready = f.inject.iter().all(|dep| f.ctx.has_service(dep));
                if !ready {
                    continue;
                }
                f.state = FiberState::Loading;
                let mut staged_effects = Vec::new();
                let res = (f.loader)(&f.ctx, &mut staged_effects);
                match res {
                    Ok(()) => {
                        f.effects.extend(staged_effects);
                        f.state = FiberState::Active;
                        transitions += 1;
                    }
                    Err(e) => {
                        // Transactional LIFO rollback of partial side effects before Failed!
                        for d in staged_effects.drain(..).rev() {
                            d.dispose();
                        }
                        f.state = FiberState::Failed;
                        return Err(e);
                    }
                }
            }
        }
        Ok(transitions)
    }

    /// Run cooperative ticks until fixed point (bounded by 108 Mala iterations).
    pub fn converge(&mut self) -> Result<usize, KernelError> {
        let mut total = 0usize;
        for _ in 0..108 {
            let n = self.tick()?;
            total += n;
            if n == 0 {
                return Ok(total);
            }
        }
        Err(KernelError::ConvergenceLimit)
    }

    /// Explicitly unload a fiber (LIFO effect stack disposal -> `Disposed`), then cascade dependents.
    pub fn unload(&mut self, id: FiberId) -> Result<(), KernelError> {
        let f = self
            .fibers
            .get_mut(&id)
            .ok_or(KernelError::WrongState(id, FiberState::Disposed))?;
        f.state = FiberState::Unloading;
        for d in f.effects.drain(..).rev() {
            d.dispose();
        }
        f.state = FiberState::Disposed;
        let _ = self.tick()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn inject_convergence_cascade_and_transactional_lifo_rollback() {
        let log: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
        let mut k = Kernel::default();

        // Register consumer BEFORE provider -> must stay Pending until provider activates!
        let log_c = Rc::clone(&log);
        let consumer_id = k.register_plugin(
            "dwm",
            &["snapshot"],
            &["dwm.receipt"],
            false,
            move |ctx, effects| {
                let val = ctx.with_service::<u32, u32>("snapshot", |v| *v)?;
                let d = ctx.provide("dwm.receipt", val + 1)?;
                effects.push(d);
                let l2 = Rc::clone(&log_c);
                effects.push(ctx.effect(move || l2.borrow_mut().push("dwm.disposed")));
                Ok(())
            },
        );

        assert_eq!(k.tick().unwrap(), 0);
        assert_eq!(k.state(consumer_id), Some(FiberState::Pending));

        let log_p = Rc::clone(&log);
        let provider_id = k.register_plugin(
            "snapshot",
            &[],
            &["snapshot"],
            false,
            move |ctx, effects| {
                let d = ctx.provide("snapshot", 61u32)?;
                effects.push(d);
                let l2 = Rc::clone(&log_p);
                effects.push(ctx.effect(move || l2.borrow_mut().push("snapshot.disposed")));
                Ok(())
            },
        );

        k.converge().unwrap();
        assert_eq!(k.state(provider_id), Some(FiberState::Active));
        assert_eq!(k.state(consumer_id), Some(FiberState::Active));
        assert_eq!(
            k.root_ctx().with_service::<u32, u32>("dwm.receipt", |v| *v),
            Ok(62)
        );

        // Unload provider -> consumer cascades back to Pending and cleans up LIFO!
        k.unload(provider_id).unwrap();
        assert_eq!(k.state(provider_id), Some(FiberState::Disposed));
        assert_eq!(k.state(consumer_id), Some(FiberState::Pending));
        assert!(!k.root_ctx().has_service("dwm.receipt"));
        assert_eq!(*log.borrow(), vec!["snapshot.disposed", "dwm.disposed"]);

        // Failing plugin mid-load rolls back its staged effects LIFO and enters Failed!
        let rb_log: Rc<RefCell<Vec<u8>>> = Rc::new(RefCell::new(Vec::new()));
        let rb1 = Rc::clone(&rb_log);
        let rb2 = Rc::clone(&rb_log);
        let fail_id = k.register_plugin("broken", &[], &[], false, move |ctx, effects| {
            let r1 = Rc::clone(&rb1);
            let r2 = Rc::clone(&rb2);
            effects.push(ctx.effect(move || r1.borrow_mut().push(1)));
            effects.push(ctx.effect(move || r2.borrow_mut().push(2)));
            Err(KernelError::Plugin(String::from("mid-load fault")))
        });
        assert!(k.tick().is_err());
        assert_eq!(k.state(fail_id), Some(FiberState::Failed));
        assert_eq!(*rb_log.borrow(), vec![2, 1]); // strict LIFO rollback!
    }
}
