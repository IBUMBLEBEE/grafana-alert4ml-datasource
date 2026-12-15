//! HashiCorp go-plugin asks the child to exit via this unary RPC.
//! Both messages are empty protobufs, represented by () in prost.
use std::{convert::Infallible, sync::Arc};
use tokio::sync::Notify;
use tonic::codegen::{http, Body, BoxFuture, Context, Poll, Service, StdError};

#[derive(Clone, Default)]
pub(super) struct Controller(Arc<Notify>);

impl Controller {
    pub(super) async fn shutdown(&self) {
        self.0.notified().await;
    }
}

impl tonic::server::NamedService for Controller {
    const NAME: &'static str = "plugin.GRPCController";
}

impl tonic::server::UnaryService<()> for Controller {
    type Response = ();
    type Future = std::future::Ready<Result<tonic::Response<()>, tonic::Status>>;

    fn call(&mut self, _: tonic::Request<()>) -> Self::Future {
        self.0.notify_one();
        std::future::ready(Ok(tonic::Response::new(())))
    }
}

impl<B> Service<http::Request<B>> for Controller
where
    B: Body + Send + 'static,
    B::Error: Into<StdError> + Send,
{
    type Response = http::Response<tonic::body::BoxBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let controller = self.clone();
        Box::pin(async move {
            if request.uri().path() != "/plugin.GRPCController/Shutdown" {
                return Ok(tonic::Status::unimplemented("unknown controller method").into_http());
            }
            let mut grpc = tonic::server::Grpc::new(tonic::codec::ProstCodec::default());
            Ok(grpc.unary(controller, request).await)
        })
    }
}
